package com.absolutelynotxine.pac.minecraft;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.genai.Generator;
import ai.onnxruntime.genai.GeneratorParams;
import ai.onnxruntime.genai.Model;
import ai.onnxruntime.genai.Sequences;
import ai.onnxruntime.genai.Tokenizer;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import net.minecraftforge.fml.loading.FMLPaths;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Compact in-process conversational model for PAC.
 *
 * SmolLM2-135M-Instruct is embedded as an ONNX Runtime GenAI model directory.
 * The inference loop, tokenizer, KV-cache and native runtime are loaded inside
 * the Forge process. There is no localhost service or hosted API.
 *
 * The model is a shared language capability. Individual memories, dialogue
 * history and relationships are supplied by the caller from each subject's
 * private state.
 */
public final class PACSmolLanguageModel {
    public static final String MODEL_DIRECTORY_NAME = "smollm2-135m-instruct-int4-cpu";
    private static final String RESOURCE_ROOT =
            "/assets/pac/models/" + MODEL_DIRECTORY_NAME + "/";
    private static final String PAC_OWNED_MANIFEST_HEADER =
            "# PAC-EMBEDDED-MODEL-MANIFEST-V1";
    private static final String PREVIOUS_SHA_MANIFEST_HEADER =
            "# SHA-256 followed by relative file path for every embedded model file";
    private static final String PREVIOUS_PATH_MANIFEST_HEADER =
            "# Relative file paths embedded in the PAC JAR";
    private static final int DEFAULT_MAX_NEW_TOKENS = 128;
    private static final int MAX_NEW_TOKENS = 192;
    private static final int MAX_TOTAL_TOKENS = 4096;
    private static final double TEMPERATURE = 0.74D;
    private static final double TOP_P = 0.90D;
    private static final int TOP_K = 32;
    private static final double REPETITION_PENALTY = 1.08D;

    private static final Gson GSON = new GsonBuilder().disableHtmlEscaping().create();
    private static final ExecutorService LOADER = Executors.newSingleThreadExecutor(runnable -> {
        Thread thread = new Thread(runnable, "PAC-SmolLM2-Loader");
        thread.setDaemon(true);
        return thread;
    });
    private static final PACSmolLanguageModel INSTANCE = new PACSmolLanguageModel();

    private final Object lock = new Object();
    private volatile Model model;
    private volatile Tokenizer tokenizer;
    private volatile Path loadedDirectory;
    private volatile String chatTemplate;
    private volatile String lastFailure;

    private PACSmolLanguageModel() {
    }

    public static PACSmolLanguageModel getInstance() {
        return INSTANCE;
    }

    public static Path defaultModelDirectory() {
        return FMLPaths.CONFIGDIR.get().resolve("pac").resolve(MODEL_DIRECTORY_NAME);
    }

    public boolean isLoaded() {
        return model != null && tokenizer != null;
    }

    public String statusLine() {
        if (isLoaded()) {
            return "SmolLM2-135M-Instruct INT4 ready | in-process ONNX Runtime GenAI | "
                    + loadedDirectory + " | no external server";
        }
        if (lastFailure != null) return "PAC compact language model unavailable: " + lastFailure;
        return "PAC compact language model not loaded. Expected: " + defaultModelDirectory()
                + " | first load extracts the embedded model from the Forge JAR.";
    }

    public CompletableFuture<String> loadAsync() {
        return CompletableFuture.supplyAsync(this::loadBlocking, LOADER);
    }

    private String loadBlocking() {
        Path directory = defaultModelDirectory().toAbsolutePath().normalize();
        synchronized (lock) {
            if (isLoaded() && directory.equals(loadedDirectory)) {
                return "PAC compact language model is already loaded.";
            }
            try {
                ensureModelDirectory(directory);

                // GenAI 0.20.0 is linked against ONNX Runtime 1.26.0.
                // Load the same ORT version through PAC's Jar-in-Jar runtime
                // and let GenAI reuse that process library instead of loading
                // a second copy of onnxruntime.dll from its own resources.
                System.setProperty("onnxruntime-genai.native.onnxruntime.skip", "true");
                OrtEnvironment.getEnvironment();

                Model candidateModel = new Model(directory.toString());
                Tokenizer candidateTokenizer = null;
                try {
                    candidateTokenizer = new Tokenizer(candidateModel);
                    String candidateTemplate = readChatTemplate(directory);
                    Model previousModel = model;
                    Tokenizer previousTokenizer = tokenizer;
                    model = candidateModel;
                    tokenizer = candidateTokenizer;
                    chatTemplate = candidateTemplate;
                    loadedDirectory = directory;
                    lastFailure = null;
                    closeQuietly(previousTokenizer);
                    closeQuietly(previousModel);
                } catch (Exception exception) {
                    closeQuietly(candidateTokenizer);
                    closeQuietly(candidateModel);
                    throw exception;
                }
                return "Loaded PAC's embedded SmolLM2-135M-Instruct INT4 model: "
                        + directory + " | local inference only.";
            } catch (Exception exception) {
                lastFailure = rootMessage(exception);
                throw new IllegalStateException(
                        "Could not load PAC's compact in-process language model: " + lastFailure,
                        exception);
            }
        }
    }

    public String generate(String systemInstruction, String userContext, int requestedNewTokens) {
        if (model == null || tokenizer == null) loadBlocking();

        Model currentModel = model;
        Tokenizer currentTokenizer = tokenizer;
        if (currentModel == null || currentTokenizer == null) {
            throw new IllegalStateException("PAC compact language model is not available.");
        }

        int outputBudget = Math.max(32, Math.min(MAX_NEW_TOKENS, requestedNewTokens));
        String prompt = applyConversationTemplate(
                currentTokenizer,
                systemInstruction == null ? "" : systemInstruction,
                userContext == null ? "" : userContext
        );

        try (Sequences encoded = currentTokenizer.encode(prompt)) {
            int[] inputTokens = encoded.getSequence(0);
            if (inputTokens.length == 0) {
                throw new IllegalStateException("PAC language tokenizer returned an empty prompt.");
            }
            if (inputTokens.length + outputBudget > MAX_TOTAL_TOKENS) {
                throw new IllegalStateException(
                        "PAC conversation context is too long: " + inputTokens.length
                                + " tokens. Reduce subject memory context before generation.");
            }

            try (GeneratorParams parameters = new GeneratorParams(currentModel)) {
                parameters.setSearchOption("max_length", (double) (inputTokens.length + outputBudget));
                // Match the sampling policy used by fine-tuning and held-out evaluation.
                parameters.setSearchOption("temperature", TEMPERATURE);
                parameters.setSearchOption("top_p", TOP_P);
                parameters.setSearchOption("top_k", (double) TOP_K);
                parameters.setSearchOption("repetition_penalty", REPETITION_PENALTY);
                parameters.setSearchOption("do_sample", true);

                try (Generator generator = new Generator(currentModel, parameters)) {
                    generator.appendTokenSequences(encoded);
                    while (!generator.isDone()) {
                        generator.generateNextToken();
                    }
                    int[] complete = generator.getSequence(0);
                    if (complete.length <= inputTokens.length) return "[SILENCE]";
                    int[] generated = Arrays.copyOfRange(
                            complete, inputTokens.length, complete.length);
                    String decoded = currentTokenizer.decode(generated);
                    return cleanGeneratedText(decoded);
                }
            }
        } catch (Exception exception) {
            lastFailure = rootMessage(exception);
            throw new IllegalStateException(
                    "SmolLM2 generation failed: " + lastFailure, exception);
        }
    }

    private String applyConversationTemplate(
            Tokenizer activeTokenizer,
            String systemInstruction,
            String userContext
    ) {
        JsonArray messages = new JsonArray();
        JsonObject system = new JsonObject();
        system.addProperty("role", "system");
        system.addProperty("content", systemInstruction);
        JsonObject user = new JsonObject();
        user.addProperty("role", "user");
        user.addProperty("content", userContext);
        messages.add(system);
        messages.add(user);

        String json = GSON.toJson(messages);
        String template = chatTemplate;
        if (template != null && !template.isBlank()) {
            try {
                return activeTokenizer.applyChatTemplate(template, json, null, true);
            } catch (Exception ignored) {
                // Keep a deterministic ChatML fallback for model builder
                // exports which omit or rewrite tokenizer_config.chat_template.
            }
        }
        return "<|im_start|>system\n" + systemInstruction + "<|im_end|>\n"
                + "<|im_start|>user\n" + userContext + "<|im_end|>\n"
                + "<|im_start|>assistant\n";
    }

    static String cleanGeneratedText(String generated) {
        if (generated == null) return "[SILENCE]";
        String value = generated
                .replaceAll("(?s)<\\|im_end\\|>.*$", "")
                .replaceAll("(?s)<\\|endoftext\\|>.*$", "")
                .replaceAll("(?s)<\\|im_start\\|>.*$", "")
                .replaceAll("[\\r\\n]+", " ")
                .replaceAll("\\s{2,}", " ")
                .strip();
        return value.isBlank() ? "[SILENCE]" : value;
    }

    private static void ensureModelDirectory(Path directory) throws IOException {
        Path config = directory.resolve("genai_config.json");
        Path graph = directory.resolve("model.onnx");
        Path tokenizerFile = directory.resolve("tokenizer.json");
        Path tokenizerConfig = directory.resolve("tokenizer_config.json");
        Path manifest = directory.resolve("pac-model-manifest.txt");
        Path extractingMarker = directory.resolve(".pac-embedded-extraction-incomplete");

        String embeddedManifest = readEmbeddedManifest();
        List<String> manifestLines = embeddedManifest.lines().toList();
        boolean manifestExists = Files.isRegularFile(manifest);
        List<String> previousManifestLines = manifestExists
                ? Files.readAllLines(manifest, StandardCharsets.UTF_8) : List.of();
        boolean coreFilesPresent = Files.isRegularFile(config) && Files.isRegularFile(graph)
                && Files.isRegularFile(tokenizerFile) && Files.isRegularFile(tokenizerConfig);
        if (isCurrentBundle(directory, embeddedManifest)) return;
        if (shouldPreserveExistingModelDirectory(
                Files.exists(extractingMarker), coreFilesPresent,
                manifestExists ? previousManifestLines : null)) {
            // A model without a PAC-owned manifest is user-managed and remains an override.
            return;
        }

        Files.createDirectories(directory);
        Files.writeString(extractingMarker, "PAC model extraction is incomplete.",
                StandardCharsets.UTF_8);

        Set<Path> currentBundleFiles = new HashSet<>();
        for (String line : manifestLines) {
            String manifestLine = line.strip();
            if (manifestLine.isEmpty() || manifestLine.startsWith("#")) continue;
            int separator = manifestLine.indexOf(' ');
            if (separator != 64) {
                throw new IOException("Invalid SHA-256 model manifest entry: " + manifestLine);
            }
            String expectedHash = manifestLine.substring(0, separator)
                    .toLowerCase(java.util.Locale.ROOT);
            if (!expectedHash.matches("[0-9a-f]{64}")) {
                throw new IOException("Invalid SHA-256 digest in model manifest: " + manifestLine);
            }
            String relativeName = manifestLine.substring(separator + 1).strip();
            if (relativeName.isEmpty()) {
                throw new IOException("Model manifest entry has no relative path.");
            }

            Path relative = Path.of(relativeName).normalize();
            if (relative.isAbsolute() || relative.startsWith("..")) {
                throw new IOException("Unsafe path in embedded model manifest: " + relativeName);
            }
            Path target = directory.resolve(relative).normalize();
            if (!target.startsWith(directory)) {
                throw new IOException("Model manifest path escapes the model directory.");
            }
            currentBundleFiles.add(relative);
            String portableName = relative.toString().replace(java.io.File.separatorChar, '/');
            if (Files.isRegularFile(target) && expectedHash.equals(sha256(target))) continue;

            String resourceName = RESOURCE_ROOT + portableName;
            try (InputStream file = PACSmolLanguageModel.class.getResourceAsStream(resourceName)) {
                if (file == null) {
                    throw new IOException("Missing embedded SmolLM2 model file: " + resourceName);
                }
                Files.createDirectories(target.getParent());
                Path temporary = target.resolveSibling(target.getFileName() + ".tmp");
                Files.copy(file, temporary, StandardCopyOption.REPLACE_EXISTING);
                if (!expectedHash.equals(sha256(temporary))) {
                    Files.deleteIfExists(temporary);
                    throw new IOException("SHA-256 mismatch while extracting embedded model file: "
                            + relativeName);
                }
                try {
                    Files.move(temporary, target, StandardCopyOption.ATOMIC_MOVE,
                            StandardCopyOption.REPLACE_EXISTING);
                } catch (java.nio.file.AtomicMoveNotSupportedException unsupported) {
                    Files.move(temporary, target, StandardCopyOption.REPLACE_EXISTING);
                }
            }
        }

        if (!Files.isRegularFile(config) || !Files.isRegularFile(graph)
                || !Files.isRegularFile(tokenizerFile) || !Files.isRegularFile(tokenizerConfig)
                || !allManifestFilesPresent(directory, manifestLines)) {
            throw new IOException("Embedded SmolLM2 extraction did not produce a complete GenAI model directory.");
        }
        removeObsoleteBundleFiles(
                directory,
                isPacOwnedManifest(previousManifestLines) ? previousManifestLines : List.of(),
                currentBundleFiles);
        Files.writeString(manifest, embeddedManifest, StandardCharsets.UTF_8);
        Files.deleteIfExists(extractingMarker);
    }

    private static String readEmbeddedManifest() throws IOException {
        try (InputStream stream = PACSmolLanguageModel.class.getResourceAsStream(
                RESOURCE_ROOT + "pac-model-manifest.txt")) {
            if (stream == null) {
                throw new IOException("Embedded SmolLM2 model manifest is missing from the PAC JAR.");
            }
            String manifest = new String(stream.readAllBytes(), StandardCharsets.UTF_8);
            if (!manifest.lines().map(String::strip)
                    .anyMatch(PAC_OWNED_MANIFEST_HEADER::equals)) {
                throw new IOException("Embedded SmolLM2 model manifest has an unknown format header.");
            }
            return manifest;
        }
    }

    static boolean isPacOwnedManifest(List<String> entries) {
        if (entries == null) return false;
        for (String entry : entries) {
            if (entry == null || entry.isBlank()) continue;
            String header = entry.strip();
            return PAC_OWNED_MANIFEST_HEADER.equals(header)
                    || PREVIOUS_SHA_MANIFEST_HEADER.equals(header)
                    || PREVIOUS_PATH_MANIFEST_HEADER.equals(header);
        }
        return false;
    }

    static boolean shouldPreserveExistingModelDirectory(
            boolean extractionInterrupted,
            boolean coreFilesPresent,
            List<String> installedManifestLines
    ) {
        return !extractionInterrupted && coreFilesPresent
                && !isPacOwnedManifest(installedManifestLines);
    }

    static boolean isCurrentBundle(Path directory, String embeddedManifest) {
        Path manifest = directory.resolve("pac-model-manifest.txt");
        if (!Files.isRegularFile(manifest) || embeddedManifest == null
                || !isPacOwnedManifest(embeddedManifest.lines().toList())) return false;
        try {
            String installedManifest = Files.readString(manifest, StandardCharsets.UTF_8);
            return installedManifest.equals(embeddedManifest)
                    && allManifestFilesPresent(directory, embeddedManifest.lines().toList());
        } catch (IOException failure) {
            return false;
        }
    }

    /**
     * Removes only obsolete files that the previous PAC manifest owned and whose
     * contents still match its recorded digest. Modified/user-provided files survive.
     */
    static void removeObsoleteBundleFiles(
            Path directory, List<String> previousEntries, Set<Path> currentBundleFiles
    ) throws IOException {
        if (directory == null || previousEntries == null || currentBundleFiles == null
                || !isPacOwnedManifest(previousEntries)) return;
        Path root = directory.toAbsolutePath().normalize();
        for (String entry : previousEntries) {
            if (entry == null || entry.isBlank() || entry.strip().startsWith("#")) continue;
            String line = entry.strip();
            int separator = line.indexOf(' ');
            if (separator != 64) continue; // Do not delete entries from legacy path-only manifests.
            String previousHash = line.substring(0, separator).toLowerCase(java.util.Locale.ROOT);
            if (!previousHash.matches("[0-9a-f]{64}")) continue;
            String relativeName = line.substring(separator + 1).strip();
            if (relativeName.isEmpty()) continue;

            final Path relative;
            try {
                relative = Path.of(relativeName).normalize();
            } catch (RuntimeException invalidPath) {
                continue;
            }
            if (relative.isAbsolute() || relative.startsWith("..")
                    || currentBundleFiles.contains(relative)) continue;
            Path obsolete = root.resolve(relative).normalize();
            if (!obsolete.startsWith(root) || !Files.isRegularFile(obsolete)) continue;
            if (previousHash.equals(sha256(obsolete))) {
                Files.deleteIfExists(obsolete);
            }
        }
    }

    static boolean allManifestFilesPresent(Path directory, List<String> entries) {
        if (entries == null || entries.isEmpty()) return false;
        int parsedEntries = 0;
        for (String entry : entries) {
            if (entry == null || entry.isBlank() || entry.strip().startsWith("#")) continue;
            String manifestLine = entry.strip();
            int separator = manifestLine.indexOf(' ');
            if (separator != 64) return false;
            String expectedHash = manifestLine.substring(0, separator)
                    .toLowerCase(java.util.Locale.ROOT);
            if (!expectedHash.matches("[0-9a-f]{64}")) return false;
            String relativeName = manifestLine.substring(separator + 1).strip();
            if (relativeName.isEmpty()) return false;
            Path relative;
            try {
                relative = Path.of(relativeName).normalize();
            } catch (RuntimeException invalidPath) {
                return false;
            }
            if (relative.isAbsolute() || relative.startsWith("..")) return false;
            Path file = directory.resolve(relative).normalize();
            if (!file.startsWith(directory) || !Files.isRegularFile(file)) return false;
            try {
                if (!expectedHash.equals(sha256(file))) return false;
            } catch (IOException failure) {
                return false;
            }
            parsedEntries++;
        }
        return parsedEntries > 0;
    }

    static String sha256(Path file) throws IOException {
        final MessageDigest digest;
        try {
            digest = MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException impossible) {
            throw new IOException("SHA-256 is unavailable in this Java runtime.", impossible);
        }
        try (InputStream input = Files.newInputStream(file)) {
            byte[] buffer = new byte[64 * 1024];
            int count;
            while ((count = input.read(buffer)) >= 0) {
                if (count > 0) digest.update(buffer, 0, count);
            }
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    private static String readChatTemplate(Path modelDirectory) {
        Path configPath = modelDirectory.resolve("tokenizer_config.json");
        if (!Files.isRegularFile(configPath)) return "";
        try {
            JsonObject config = JsonParser.parseString(
                    Files.readString(configPath, StandardCharsets.UTF_8)).getAsJsonObject();
            JsonElement template = config.get("chat_template");
            if (template == null || template.isJsonNull()) return "";
            if (template.isJsonPrimitive()) return template.getAsString();
            if (template.isJsonArray()) {
                JsonArray templates = template.getAsJsonArray();
                for (JsonElement candidate : templates) {
                    if (!candidate.isJsonObject()) continue;
                    JsonObject object = candidate.getAsJsonObject();
                    if (object.has("name") && "default".equals(object.get("name").getAsString())
                            && object.has("template")) {
                        return object.get("template").getAsString();
                    }
                }
                for (JsonElement candidate : templates) {
                    if (candidate.isJsonObject() && candidate.getAsJsonObject().has("template")) {
                        return candidate.getAsJsonObject().get("template").getAsString();
                    }
                }
            }
        } catch (Exception ignored) {
        }
        return "";
    }

    private static String rootMessage(Throwable throwable) {
        Throwable current = throwable;
        while (current.getCause() != null && current.getCause() != current) {
            current = current.getCause();
        }
        String message = current.getMessage();
        return message == null || message.isBlank()
                ? current.getClass().getSimpleName() : message;
    }

    private static void closeQuietly(AutoCloseable value) {
        if (value == null) return;
        try {
            value.close();
        } catch (Exception ignored) {
        }
    }

    public void unload() {
        synchronized (lock) {
            closeQuietly(tokenizer);
            closeQuietly(model);
            tokenizer = null;
            model = null;
            loadedDirectory = null;
            chatTemplate = null;
        }
    }
}
