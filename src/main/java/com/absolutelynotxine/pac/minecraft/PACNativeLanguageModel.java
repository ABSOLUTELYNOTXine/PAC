package com.absolutelynotxine.pac.minecraft;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;
import net.minecraftforge.fml.loading.FMLPaths;

import java.io.IOException;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ThreadLocalRandom;

/**
 * In-process inference for PAC's own byte-level recurrent language model.
 *
 * The model is authored and trained in native-model/. No remote endpoint,
 * external model server, downloaded weights or third-party pretrained model
 * participates in generation. ONNX Runtime executes PAC's exported graph.
 */
public final class PACNativeLanguageModel {
    public static final int VOCAB_SIZE = 259;
    public static final int BOS_TOKEN = 256;
    public static final int EOS_TOKEN = 257;
    public static final int PAD_TOKEN = 258;
    public static final int DEFAULT_MAX_OUTPUT_BYTES = 256;
    private static final int MAX_CONTEXT_BYTES = 1536;
    private static final int MAX_OUTPUT_LIMIT = 512;
    private static final double TEMPERATURE = 0.82D;
    private static final double REPEATED_NGRAM_PENALTY = 0.72D;
    private static final int REPETITION_NGRAM_BYTES = 4;
    private static final int TOP_K = 16;

    private static final ExecutorService LOADER = Executors.newSingleThreadExecutor(runnable -> {
        Thread thread = new Thread(runnable, "PAC-Native-Language-Loader");
        thread.setDaemon(true);
        return thread;
    });

    private static final PACNativeLanguageModel INSTANCE = new PACNativeLanguageModel();

    private final Object lock = new Object();
    private volatile OrtEnvironment environment;
    private volatile OrtSession session;
    private volatile OrtSession.SessionOptions sessionOptions;
    private volatile Path loadedPath;
    private volatile int loadedLayers;
    private volatile int loadedHiddenSize;
    private volatile String lastFailure;

    private PACNativeLanguageModel() {
    }

    public static PACNativeLanguageModel getInstance() {
        return INSTANCE;
    }

    public static Path defaultModelPath() {
        return FMLPaths.CONFIGDIR.get().resolve("pac").resolve("pac_language_step.onnx");
    }

    public boolean isLoaded() {
        return session != null;
    }

    public String statusLine() {
        OrtSession current = session;
        if (current != null) {
            return "PAC-native language model ready: " + loadedPath
                    + " | byte-vocabulary v1 | recurrent layers=" + loadedLayers
                    + " | hidden size=" + loadedHiddenSize + " | pretrained weights=false";
        }
        if (lastFailure != null) return "PAC-native language model unavailable: " + lastFailure;
        return "PAC-native language model not loaded. Expected: " + defaultModelPath()
                + " | no external language server is used.";
    }

    public CompletableFuture<String> loadAsync() {
        return CompletableFuture.supplyAsync(this::loadBlocking, LOADER);
    }

    private String loadBlocking() {
        Path path = defaultModelPath().toAbsolutePath().normalize();
        if (!Files.isRegularFile(path)) {
            extractBundledModel(path);
        }

        synchronized (lock) {
            if (session != null && path.equals(loadedPath)) {
                return "PAC-native language model is already loaded: " + path;
            }

            OrtEnvironment candidateEnvironment = environment;
            if (candidateEnvironment == null) {
                candidateEnvironment = OrtEnvironment.getEnvironment();
            }
            OrtSession.SessionOptions candidateOptions = null;
            OrtSession candidateSession = null;
            boolean committed = false;
            try {
                candidateOptions = new OrtSession.SessionOptions();
                candidateOptions.setIntraOpNumThreads(1);
                candidateOptions.setInterOpNumThreads(1);
                candidateOptions.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.EXTENDED_OPT);
                candidateSession = candidateEnvironment.createSession(path.toString(), candidateOptions);
                validateContract(candidateSession);

                OrtSession oldSession = session;
                OrtSession.SessionOptions oldOptions = sessionOptions;
                environment = candidateEnvironment;
                session = candidateSession;
                sessionOptions = candidateOptions;
                loadedPath = path;
                Map<String, String> metadata = candidateSession.getMetadata().getCustomMetadata();
                loadedLayers = Integer.parseInt(metadata.get("pac.layers"));
                loadedHiddenSize = Integer.parseInt(metadata.get("pac.hidden_size"));
                lastFailure = null;
                committed = true;
                closeQuietly(oldSession);
                closeQuietly(oldOptions);
                return "Loaded PAC's own language model: " + path
                        + " | pretrained weights=false | tokenizer=UTF-8 bytes.";
            } catch (Exception exception) {
                lastFailure = rootMessage(exception);
                throw new IllegalStateException(
                        "PAC-native language model failed its tensor or metadata contract: " + lastFailure,
                        exception);
            } finally {
                if (!committed) {
                    closeQuietly(candidateSession);
                    closeQuietly(candidateOptions);
                }
            }
        }
    }

    /**
     * The Forge CI build embeds the trained PAC model in the JAR. Extract it
     * once to config/pac so users do not need to copy or download model files.
     * An existing config file remains an explicit local override.
     */
    private void extractBundledModel(Path target) {
        Path temporary = target.resolveSibling(target.getFileName() + ".tmp");
        try {
            Files.createDirectories(target.getParent());
            try (var bundled = PACNativeLanguageModel.class.getResourceAsStream(
                    "/assets/pac/models/pac_language_step.onnx")) {
                if (bundled == null) {
                    throw new IllegalStateException(
                            "PAC's embedded language model is missing from this mod JAR. "
                                    + "Use a Forge artifact produced by the PAC Native Models and Forge Build workflow.");
                }
                Files.copy(bundled, temporary, StandardCopyOption.REPLACE_EXISTING);
            }
            try {
                Files.move(temporary, target, StandardCopyOption.ATOMIC_MOVE,
                        StandardCopyOption.REPLACE_EXISTING);
            } catch (java.nio.file.AtomicMoveNotSupportedException unsupported) {
                Files.move(temporary, target, StandardCopyOption.REPLACE_EXISTING);
            }
        } catch (IOException exception) {
            try {
                Files.deleteIfExists(temporary);
            } catch (IOException cleanupFailure) {
                exception.addSuppressed(cleanupFailure);
            }
            lastFailure = rootMessage(exception);
            throw new IllegalStateException(
                    "Could not extract PAC's embedded language model to " + target + ": " + lastFailure,
                    exception);
        } catch (RuntimeException exception) {
            try {
                Files.deleteIfExists(temporary);
            } catch (IOException cleanupFailure) {
                exception.addSuppressed(cleanupFailure);
            }
            lastFailure = rootMessage(exception);
            throw exception;
        }
    }

    private static void validateContract(OrtSession candidate) throws OrtException {
        if (!candidate.getInputNames().containsAll(List.of("token_ids", "initial_state"))
                || !candidate.getOutputNames().containsAll(List.of("next_logits", "next_state"))) {
            throw new IllegalStateException("ONNX node names do not match PAC language schema v1.");
        }
        Map<String, String> metadata = candidate.getMetadata().getCustomMetadata();
        requireMetadata(metadata, "pac.model_family", "PACLanguageModel");
        requireMetadata(metadata, "pac.language_schema_version", "1");
        requireMetadata(metadata, "pac.vocab_size", Integer.toString(VOCAB_SIZE));
        requireMetadata(metadata, "pac.tokenizer", "utf8-byte-v1");
        requireMetadata(metadata, "pac.pretrained_weights", "false");

        Map<String, NodeInfo> inputs = candidate.getInputInfo();
        Map<String, NodeInfo> outputs = candidate.getOutputInfo();
        TensorInfo tokenInfo = tensor(inputs, "token_ids", OnnxJavaType.INT64);
        long[] tokenShape = tokenInfo.getShape();
        if (tokenShape.length != 2 || tokenShape[0] != 1L) {
            throw new IllegalStateException("PAC language token_ids must have shape [1, sequence].");
        }

        String hidden = metadata.get("pac.hidden_size");
        String layerCount = metadata.get("pac.layers");
        if (hidden == null || layerCount == null) {
            throw new IllegalStateException("PAC language model metadata is missing hidden_size or layers.");
        }
        int hiddenSize = Integer.parseInt(hidden);
        int layers = Integer.parseInt(layerCount);
        if (hiddenSize < 32 || layers < 1 || layers > 4) {
            throw new IllegalStateException("PAC language model dimensions are outside the supported range.");
        }

        requireShape(tensor(inputs, "initial_state", OnnxJavaType.FLOAT).getShape(),
                layers, 1, hiddenSize);
        requireShape(tensor(outputs, "next_logits", OnnxJavaType.FLOAT).getShape(),
                1, VOCAB_SIZE);
        requireShape(tensor(outputs, "next_state", OnnxJavaType.FLOAT).getShape(),
                layers, 1, hiddenSize);
    }

    private static TensorInfo tensor(Map<String, NodeInfo> nodes, String name, OnnxJavaType expected) {
        NodeInfo node = nodes.get(name);
        if (node == null || !(node.getInfo() instanceof TensorInfo info) || info.type != expected) {
            throw new IllegalStateException("PAC language tensor " + name + " is missing or has the wrong type.");
        }
        return info;
    }

    private static void requireShape(long[] actual, long... expected) {
        if (!Arrays.equals(actual, expected)) {
            throw new IllegalStateException("PAC language tensor shape mismatch: "
                    + Arrays.toString(actual) + " expected " + Arrays.toString(expected));
        }
    }

    private static void requireMetadata(Map<String, String> metadata, String key, String expected) {
        if (!expected.equals(metadata.get(key))) {
            throw new IllegalStateException("PAC language metadata " + key
                    + " must be '" + expected + "', found '" + metadata.get(key) + "'.");
        }
    }

    public GenerationResult generate(
            String prompt, int requestedOutputBytes, float[][][] previousSubjectState) {
        if (prompt == null || prompt.isBlank()) {
            return new GenerationResult("[SILENCE]", previousSubjectState);
        }
        if (session == null) loadBlocking();

        OrtSession current = session;
        OrtEnvironment env = environment;
        if (current == null || env == null) {
            throw new IllegalStateException("PAC-native language model is not available.");
        }

        long[] initialTokens = encodePrompt(prompt);

        int maximumOutput = Math.max(24, Math.min(MAX_OUTPUT_LIMIT, requestedOutputBytes));
        byte[] generated = new byte[maximumOutput];
        int generatedCount = 0;
        float[][][] state = null;
        long[] nextInput = initialTokens;

        try {
            // Metadata validation can throw OrtException and must share the
            // same failure path as the native inference calls below.
            float[][][] initialState = validatedStateOrZero(current, previousSubjectState);
            try (OnnxTensor tokenTensor = OnnxTensor.createTensor(env, new long[][]{nextInput});
                 OnnxTensor stateTensor = OnnxTensor.createTensor(env, initialState)) {
                try (OrtSession.Result result = current.run(Map.of(
                        "token_ids", tokenTensor,
                        "initial_state", stateTensor))) {
                    float[][] logits = (float[][]) result.get("next_logits")
                            .orElseThrow(() -> new IllegalStateException("Missing PAC language logits."))
                            .getValue();
                    state = (float[][][]) result.get("next_state")
                            .orElseThrow(() -> new IllegalStateException("Missing PAC language recurrent state."))
                            .getValue();
                    int token = sampleToken(logits[0], generated, generatedCount);
                    if (token == EOS_TOKEN) return new GenerationResult("[SILENCE]", state);
                    generated[generatedCount++] = (byte) token;
                    nextInput = new long[]{token};
                }
            }

            while (generatedCount < maximumOutput) {
                try (OnnxTensor tokenTensor = OnnxTensor.createTensor(env, new long[][]{nextInput});
                     OnnxTensor stateTensor = OnnxTensor.createTensor(env, state)) {
                    try (OrtSession.Result result = current.run(Map.of(
                            "token_ids", tokenTensor,
                            "initial_state", stateTensor))) {
                        float[][] logits = (float[][]) result.get("next_logits")
                                .orElseThrow(() -> new IllegalStateException("Missing PAC language logits."))
                                .getValue();
                        state = (float[][][]) result.get("next_state")
                                .orElseThrow(() -> new IllegalStateException("Missing PAC language recurrent state."))
                                .getValue();
                        int token = sampleToken(logits[0], generated, generatedCount);
                        if (token == EOS_TOKEN || token == PAD_TOKEN || token == BOS_TOKEN) break;
                        generated[generatedCount++] = (byte) token;
                        nextInput = new long[]{token};
                    }
                }
            }
        } catch (OrtException exception) {
            lastFailure = exception.getMessage();
            throw new IllegalStateException("PAC-native language inference failed: " + rootMessage(exception), exception);
        }

        String decoded = decodeGenerated(generated, generatedCount);
        return new GenerationResult(
                decoded.isBlank() ? "[SILENCE]" : decoded, state);
    }

    private static float[][][] validatedStateOrZero(
            OrtSession current, float[][][] previous) throws OrtException {
        if (previous == null) return zeroState(current);
        Map<String, String> metadata = current.getMetadata().getCustomMetadata();
        int layers = Integer.parseInt(metadata.get("pac.layers"));
        int hidden = Integer.parseInt(metadata.get("pac.hidden_size"));
        if (previous.length != layers) return zeroState(current);
        float[][][] copy = new float[layers][1][hidden];
        for (int layer = 0; layer < layers; layer++) {
            if (previous[layer] == null || previous[layer].length != 1
                    || previous[layer][0] == null || previous[layer][0].length != hidden) {
                return zeroState(current);
            }
            for (int index = 0; index < hidden; index++) {
                float value = previous[layer][0][index];
                if (!Float.isFinite(value)) return zeroState(current);
                copy[layer][0][index] = value;
            }
        }
        return copy;
    }

    static long[] encodePrompt(String prompt) {
        if (prompt == null) throw new IllegalArgumentException("prompt must not be null");
        byte[] bytes = prompt.getBytes(StandardCharsets.UTF_8);
        int start = Math.max(0, bytes.length - MAX_CONTEXT_BYTES);
        long[] tokens = new long[bytes.length - start + 1];
        tokens[0] = BOS_TOKEN;
        for (int index = start; index < bytes.length; index++) {
            tokens[index - start + 1] = Byte.toUnsignedInt(bytes[index]);
        }
        return tokens;
    }

    static String decodeGenerated(byte[] bytes, int length) {
        if (bytes == null || length < 0 || length > bytes.length) {
            throw new IllegalArgumentException("generated byte length is invalid");
        }
        return new String(Arrays.copyOf(bytes, length), StandardCharsets.UTF_8).strip();
    }

    static int sampleToken(float[] logits, byte[] history, int historyLength) {
        if (logits == null || logits.length != VOCAB_SIZE) {
            throw new IllegalArgumentException("PAC language logits must contain 259 values.");
        }
        if (historyLength < 0 || (history != null && historyLength > history.length)
                || (history == null && historyLength != 0)) {
            throw new IllegalArgumentException("PAC language byte history length is invalid.");
        }
        List<TokenScore> candidates = new ArrayList<>(TOP_K);
        for (int token = 0; token < logits.length; token++) {
            if (token == PAD_TOKEN || token == BOS_TOKEN) continue;
            if (token != EOS_TOKEN && !isPrintableByte(token)) continue;
            double score = logits[token];
            if (!Double.isFinite(score)) continue;
            score = repetitionAdjustedScore(token, score, history, historyLength);
            candidates.add(new TokenScore(token, score));
        }
        candidates.sort(Comparator.comparingDouble(TokenScore::score).reversed());
        if (candidates.isEmpty()) {
            throw new IllegalStateException("PAC language model returned no valid token.");
        }
        if (candidates.size() > TOP_K) candidates = candidates.subList(0, TOP_K);

        double maximum = candidates.get(0).score / TEMPERATURE;
        double total = 0.0D;
        double[] weights = new double[candidates.size()];
        for (int index = 0; index < candidates.size(); index++) {
            weights[index] = Math.exp(candidates.get(index).score / TEMPERATURE - maximum);
            total += weights[index];
        }
        double threshold = ThreadLocalRandom.current().nextDouble(total);
        for (int index = 0; index < weights.length; index++) {
            threshold -= weights[index];
            if (threshold <= 0.0D) return candidates.get(index).token;
        }
        return candidates.get(candidates.size() - 1).token;
    }

    /**
     * Penalizes a repeated four-byte continuation, not common individual
     * letters or spaces. Byte frequency is part of spelling, not word repetition.
     */
    static double repetitionAdjustedScore(
            int token, double score, byte[] history, int historyLength
    ) {
        if (token != EOS_TOKEN && history != null
                && historyLength >= REPETITION_NGRAM_BYTES - 1) {
            int repeated = repeatedNgramCount(history, historyLength, (byte) token);
            return score - REPEATED_NGRAM_PENALTY * Math.min(repeated, 2);
        }
        return score;
    }

    static int repeatedNgramCount(byte[] history, int length, byte candidate) {
        int suffixStart = length - (REPETITION_NGRAM_BYTES - 1);
        int count = 0;
        for (int start = 0; start <= length - REPETITION_NGRAM_BYTES; start++) {
            boolean matches = true;
            for (int offset = 0; offset < REPETITION_NGRAM_BYTES - 1; offset++) {
                if (history[start + offset] != history[suffixStart + offset]) {
                    matches = false;
                    break;
                }
            }
            if (matches && history[start + REPETITION_NGRAM_BYTES - 1] == candidate) {
                count++;
            }
        }
        return count;
    }

    private static boolean isPrintableByte(int token) {
        return token == 9 || token == 10 || token == 13 || token >= 32 && token <= 255;
    }

    private static float[][][] zeroState(OrtSession current) throws OrtException {
        String hidden = current.getMetadata().getCustomMetadata().get("pac.hidden_size");
        String layerCount = current.getMetadata().getCustomMetadata().get("pac.layers");
        return new float[Integer.parseInt(layerCount)][1][Integer.parseInt(hidden)];
    }

    private static String rootMessage(Throwable throwable) {
        Throwable current = throwable;
        while (current.getCause() != null && current.getCause() != current) current = current.getCause();
        String message = current.getMessage();
        return message == null || message.isBlank()
                ? current.getClass().getSimpleName() : message;
    }

    private static void closeQuietly(AutoCloseable closeable) {
        if (closeable == null) return;
        try {
            closeable.close();
        } catch (Exception ignored) {
        }
    }

    public void unload() {
        synchronized (lock) {
            closeQuietly(session);
            closeQuietly(sessionOptions);
            session = null;
            sessionOptions = null;
            loadedPath = null;
            loadedLayers = 0;
            loadedHiddenSize = 0;
        }
    }

    public void shutdown() {
        unload();
        LOADER.shutdown();
    }

    public record GenerationResult(String text, float[][][] nextState) {
        public GenerationResult {
            text = text == null ? "[SILENCE]" : text;
            if (nextState != null) {
                float[][][] copy = new float[nextState.length][][];
                for (int layer = 0; layer < nextState.length; layer++) {
                    copy[layer] = new float[nextState[layer].length][];
                    for (int batch = 0; batch < nextState[layer].length; batch++) {
                        copy[layer][batch] = Arrays.copyOf(
                                nextState[layer][batch], nextState[layer][batch].length);
                    }
                }
                nextState = copy;
            }
        }

        @Override
        public float[][][] nextState() {
            if (nextState == null) return null;
            float[][][] copy = new float[nextState.length][][];
            for (int layer = 0; layer < nextState.length; layer++) {
                copy[layer] = new float[nextState[layer].length][];
                for (int batch = 0; batch < nextState[layer].length; batch++) {
                    copy[layer][batch] = Arrays.copyOf(
                            nextState[layer][batch], nextState[layer][batch].length);
                }
            }
            return copy;
        }
    }

    private record TokenScore(int token, double score) {
    }
}
