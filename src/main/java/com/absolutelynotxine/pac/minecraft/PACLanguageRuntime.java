package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.communication.SpeechMessage;
import com.absolutelynotxine.pac.core.Experience;
import com.absolutelynotxine.pac.core.Relationship;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import net.minecraft.server.level.ServerLevel;
import net.minecraftforge.fml.loading.FMLPaths;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.Locale;
import java.util.UUID;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;

/**
 * Asynchronous local language-model bridge.
 *
 * The mod never contacts a hosted model. It sends compact, subject-specific
 * conversation context to a loopback llama.cpp-compatible endpoint.
 */
public final class PACLanguageRuntime {
    private static final Logger LOGGER = LogManager.getLogger();
    private static final Gson GSON = new GsonBuilder().disableHtmlEscaping().create();
    private static final String SILENCE = "[SILENCE]";
    private static final int MAX_PROMPT_MEMORY_ITEMS = 8;
    private static final int MAX_REPLY_CHARS = SpeechMessage.MAX_CONTENT_LENGTH;
    private static final ConcurrentMap<UUID, Boolean> ACTIVE_SUBJECTS = new ConcurrentHashMap<>();
    private static volatile Settings settings;

    private static final ThreadPoolExecutor WORKER = new ThreadPoolExecutor(
            1, 1, 0L, TimeUnit.MILLISECONDS,
            new ArrayBlockingQueue<>(32),
            new DaemonFactory(),
            new ThreadPoolExecutor.AbortPolicy()
    );
    private static volatile HttpClient HTTP = newHttpClient();

    private static HttpClient newHttpClient() {
        return HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(4))
                .version(HttpClient.Version.HTTP_1_1)
                .followRedirects(HttpClient.Redirect.NEVER)
                .build();
    }

    private static HttpResponse<String> sendWithReconnect(HttpRequest request)
            throws IOException, InterruptedException {
        try {
            return HTTP.send(request, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
        } catch (IOException firstFailure) {
            HTTP = newHttpClient();
            try {
                return HTTP.send(request, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            } catch (IOException retryFailure) {
                retryFailure.addSuppressed(firstFailure);
                throw retryFailure;
            }
        }
    }

    private PACLanguageRuntime() {
    }

    public static CompletableFuture<String> generateReply(PACSubjectEntity subject, SpeechMessage heard) {
        if (subject == null || heard == null || !isServerThread(subject)) {
            return CompletableFuture.failedFuture(
                    new IllegalArgumentException("Language prompts must be captured on the subject's server thread."));
        }
        if (!subject.getUUID().equals(heard.recipientId())) {
            return CompletableFuture.failedFuture(
                    new IllegalArgumentException("A PAC subject may generate replies only for its addressed messages."));
        }
        return submit(subject.getUUID(), buildReplyPrompt(subject, heard));
    }

    public static CompletableFuture<String> generateInitiative(
            PACSubjectEntity subject,
            PACSubjectEntity peer
    ) {
        if (peer == null || peer == subject || !peer.isAlive()
                || subject == null || subject.level() != peer.level()) {
            return CompletableFuture.failedFuture(
                    new IllegalArgumentException("Proactive peer language requires two living subjects in one server level."));
        }
        return generateInitiative(subject, peer.getUUID(), peer.getDisplayName().getString());
    }

    public static CompletableFuture<String> generateInitiative(
            PACSubjectEntity subject,
            UUID peerId,
            String peerName
    ) {
        if (subject == null || peerId == null || peerId.equals(subject.getUUID())
                || peerName == null || peerName.isBlank()
                || !subject.isAlive() || !isServerThread(subject)) {
            return CompletableFuture.failedFuture(
                    new IllegalArgumentException("Proactive language requires a valid nearby addressee."));
        }
        return submit(subject.getUUID(), buildInitiativePrompt(subject, peerId, peerName));
    }

    public enum ActionIntent {
        NONE,
        FOLLOW_SPEAKER,
        STOP,
        COLLECT_VISIBLE_ITEM
    }

    public record LanguageTurn(
            String reply, ActionIntent action, String reportPerson, boolean negativeSocialReport) {
        public LanguageTurn {
            reply = reply == null ? "" : reply;
            action = action == null ? ActionIntent.NONE : action;
            reportPerson = reportPerson == null ? "" : reportPerson.strip();
            if (reportPerson.length() > 64) reportPerson = reportPerson.substring(0, 64);
        }

        public LanguageTurn(String reply, ActionIntent action) {
            this(reply, action, "", false);
        }
    }

    /** Generate a conversational reply plus a narrowly validated game-action proposal. */
    public static CompletableFuture<LanguageTurn> generateTurn(
            PACSubjectEntity subject,
            SpeechMessage heard
    ) {
        if (subject == null || heard == null || !isServerThread(subject)) {
            return CompletableFuture.failedFuture(
                    new IllegalArgumentException("Language prompts must be captured on the subject's server thread."));
        }
        if (!subject.getUUID().equals(heard.recipientId())) {
            return CompletableFuture.failedFuture(
                    new IllegalArgumentException("A PAC subject may generate replies only for its addressed messages."));
        }
        return submit(subject.getUUID(), buildTurnPrompt(subject, heard))
                .thenApply(PACLanguageRuntime::parseLanguageTurn);
    }

    static LanguageTurn parseLanguageTurn(String raw) {
        String cleaned = sanitizeGeneratedText(raw);
        int firstBrace = cleaned.indexOf('{');
        int lastBrace = cleaned.lastIndexOf('}');
        if (firstBrace < 0 || lastBrace <= firstBrace) {
            return new LanguageTurn(cleaned, ActionIntent.NONE);
        }
        try {
            JsonObject object = JsonParser.parseString(
                    cleaned.substring(firstBrace, lastBrace + 1)).getAsJsonObject();
            String reply = object.has("reply") && !object.get("reply").isJsonNull()
                    ? object.get("reply").getAsString() : "";
            ActionIntent action = ActionIntent.NONE;
            if (object.has("action") && !object.get("action").isJsonNull()) {
                try {
                    action = ActionIntent.valueOf(
                            object.get("action").getAsString().strip().toUpperCase(Locale.ROOT));
                } catch (IllegalArgumentException ignored) {
                    action = ActionIntent.NONE;
                }
            }
            String reportPerson = object.has("report_person")
                    && !object.get("report_person").isJsonNull()
                    ? object.get("report_person").getAsString().replaceAll("[\\r\\n]+", " ").strip()
                    : "";
            String reportSentiment = object.has("report_sentiment")
                    && !object.get("report_sentiment").isJsonNull()
                    ? object.get("report_sentiment").getAsString().strip()
                    : "neutral";
            boolean negativeReport = reportSentiment.equalsIgnoreCase("negative")
                    && !reportPerson.isBlank();
            return new LanguageTurn(sanitizeGeneratedText(reply), action, reportPerson, negativeReport);
        } catch (RuntimeException malformed) {
            return new LanguageTurn(cleaned, ActionIntent.NONE);
        }
    }

    private static Prompt buildTurnPrompt(PACSubjectEntity subject, SpeechMessage heard) {
        Prompt base = buildReplyPrompt(subject, heard);
        String system = base.system() + """

                Return exactly one JSON object and no Markdown fences. It must have four keys:
                "reply" (one or two short natural sentences in the selected language),
                "action" (NONE, FOLLOW_SPEAKER, STOP or COLLECT_VISIBLE_ITEM),
                "report_person" (an exact known player name, or an empty string),
                "report_sentiment" (negative or neutral).
                Choose FOLLOW_SPEAKER only when the speaker clearly asks you to follow or
                come along. Choose STOP only when the speaker clearly asks you to stop,
                wait or stay. Choose COLLECT_VISIBLE_ITEM only when asked to pick up an item
                present in your current visible observations. Otherwise choose NONE.
                Set report_person only when you deliberately tell another tribe member about
                a person's behaviour that you personally experienced or heard from a trusted
                named tribe member, and the reply actually names that person. Set report_sentiment
                to negative only for a real warning or complaint supported by that memory.
                Never invent an attack, accusation, person or memory. For all ordinary messages,
                player conversations and apologies, leave report_person empty and sentiment neutral.
                Do not put hidden reasoning in the JSON. Escape quotation marks correctly.
                """;
        return new Prompt(system
                + "\nThink through the speaker's intent privately before choosing. Never reveal hidden reasoning.",
                base.user() + "\nChoose an action only when the speaker's intent is clear.");
    }

    private static CompletableFuture<String> submit(UUID subjectId, Prompt prompt) {
        Settings current = settings();
        if (!current.enabled()) {
            return CompletableFuture.failedFuture(
                    new IllegalStateException("PAC conversational model is disabled in config/pac/language.json."));
        }
        if (!isLoopbackEndpoint(current.endpoint())) {
            return CompletableFuture.failedFuture(
                    new IllegalStateException("PAC language endpoint must use localhost for privacy."));
        }
        if (ACTIVE_SUBJECTS.putIfAbsent(subjectId, Boolean.TRUE) != null) {
            return CompletableFuture.failedFuture(
                    new IllegalStateException("This subject already has a language request in flight."));
        }

        try {
            CompletableFuture<String> result = CompletableFuture.supplyAsync(
                    () -> request(current, prompt), WORKER
            );
            return result.whenComplete((ignored, failure) -> ACTIVE_SUBJECTS.remove(subjectId));
        } catch (RejectedExecutionException rejected) {
            ACTIVE_SUBJECTS.remove(subjectId);
            return CompletableFuture.failedFuture(
                    new IllegalStateException("PAC language request queue is full.", rejected));
        }
    }

    private static String request(Settings current, Prompt prompt) {
        JsonObject payload = new JsonObject();
        payload.addProperty("model", current.model());
        payload.addProperty("temperature", 0.75D);
        payload.addProperty("top_p", 0.82D);
        payload.addProperty("top_k", 20);
        payload.addProperty("presence_penalty", 1.15D);
        payload.addProperty("max_tokens", current.maxTokens());
        payload.addProperty("stream", false);

        JsonArray messages = new JsonArray();
        JsonObject system = new JsonObject();
        system.addProperty("role", "system");
        system.addProperty("content", prompt.system());
        JsonObject user = new JsonObject();
        user.addProperty("role", "user");
        user.addProperty("content", prompt.user());
        messages.add(system);
        messages.add(user);
        payload.add("messages", messages);

        HttpRequest request = HttpRequest.newBuilder(URI.create(current.endpoint()))
                .timeout(Duration.ofSeconds(current.timeoutSeconds()))
                .header("Content-Type", "application/json; charset=utf-8")
                .POST(HttpRequest.BodyPublishers.ofString(GSON.toJson(payload), StandardCharsets.UTF_8))
                .build();
        try {
            HttpResponse<String> response;
            try {
                response = sendWithReconnect(request);
            } catch (IOException connectionFailure) {
                if (!current.autoStart()) {
                    throw new IllegalStateException("The local language server is offline and autoStart is disabled. "
                            + "Run /pac language start or enable autoStart in config/pac/language.json.",
                            connectionFailure);
                }
                try {
                    PACLanguageServerManager.start(current.endpoint(), false)
                            .get(180L, TimeUnit.SECONDS);
                } catch (Exception startupFailure) {
                    throw new IllegalStateException("PAC could not start its local language model: "
                            + rootMessage(startupFailure)
                            + ". Install llama.cpp once with 'winget install llama.cpp'. "
                            + "Startup details are in config/pac/llama-server.log.",
                            startupFailure);
                }
                response = sendWithReconnect(request);
            }
            if (response.statusCode() < 200 || response.statusCode() >= 300) {
                throw new IllegalStateException(
                        "Local language server returned HTTP " + response.statusCode() + ".");
            }
            JsonObject root = JsonParser.parseString(response.body()).getAsJsonObject();
            String generated = root.getAsJsonArray("choices")
                    .get(0).getAsJsonObject()
                    .getAsJsonObject("message")
                    .get("content").getAsString();
            return sanitizeGeneratedText(generated);
        } catch (IOException exception) {
            throw new IllegalStateException(
                    "Local PAC language I/O failed at " + current.endpoint()
                            + " (" + exception.getClass().getSimpleName() + "). "
                            + "Check that llama.cpp is listening on 127.0.0.1:8080.", exception);
        } catch (InterruptedException exception) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("PAC language generation was interrupted.", exception);
        } catch (IllegalStateException exception) {
            throw exception;
        } catch (RuntimeException exception) {
            throw new IllegalStateException("Invalid response from the local PAC language model.", exception);
        }
    }

    static String sanitizeGeneratedText(String value) {
        if (value == null) return "";
        String cleaned = value
                .replaceAll("(?is)<think>.*?(?:</think>|$)", " ")
                .replaceAll("(?is)</?think>", " ")
                .replaceAll("(?m)^\\s*(assistant|response)\\s*:\\s*", "")
                .strip();
        if (cleaned.isBlank()) return "";
        if (cleaned.equalsIgnoreCase(SILENCE)
                || cleaned.toUpperCase(Locale.ROOT).startsWith(SILENCE)) {
            return SILENCE;
        }
        cleaned = cleaned.replaceAll("[\\r\\n]+", " ").replaceAll("\\s{2,}", " ").strip();
        if (cleaned.length() > MAX_REPLY_CHARS) {
            cleaned = cleaned.substring(0, MAX_REPLY_CHARS).stripTrailing();
        }
        return cleaned;
    }

    private static Prompt buildReplyPrompt(PACSubjectEntity subject, SpeechMessage heard) {
        String identity = subject.getDisplayName().getString();
        String language = settings().language();
        Relationship relationship = subject.mind().relationshipWith(heard.speakerId());
        String system = """
                You are %s, an autonomous member of a small prehistoric tribe living
                inside a Minecraft world. Speak as yourself, not as an AI assistant or narrator.
                Use concise, natural, varied conversational language in %s. Listen carefully
                to the actual meaning, implied intent and emotional tone of the speaker.
                Privately compare what was said with your own memories, observations,
                beliefs, uncertainties and relationship with the speaker before answering.
                Distinguish a sincere apology or explanation from a threat, joke, request
                or ordinary statement. Ask for clarification when intent is ambiguous.
                You may disagree, negotiate, explain a plan, offer help or change your
                mind when evidence warrants it. Do not invent events, items or abilities.
                Do not expose private reasoning. Do not produce generic filler greetings.
                If no response is socially useful, return exactly [SILENCE].
                Keep the spoken answer to one or two short, specific sentences in %s.
                """.formatted(identity, language, language);

        StringBuilder context = new StringBuilder();
        context.append("Current shared tribal plan: ").append(tribePlanContext(subject)).append('\n');
        context.append("You are part of a tribe. Ordinary conversations can cover scouting, "
                + "food, water, shelter, safety, resources, shared work, disagreements and plans. "
                + "Do not merely repeat that you see another person.\n");
        context.append("Your current activity: ")
                .append(subject.describeCurrentAction(false)).append('\n');
        context.append("Your current destination: ")
                .append(subject.describeCurrentDestination(false)).append('\n');
        context.append("Items you are carrying: ").append(subject.describeInventory()).append('\n');
        context.append("Your relationship with ").append(heard.speakerName())
                .append(": familiarity=").append(format(relationship.familiarity()))
                .append(", trust=").append(format(relationship.trust()))
                .append(", bond=").append(format(relationship.bond())).append('\n');
        context.append("Recent personal memories:\n")
                .append(recentMemoryText(subject));
        context.append("\nEvidence-based current understanding:\n")
                .append(subject.mind().reasoningCore().languageContext(5));
        context.append("\nYour active cognitive questions:\n")
                .append(subject.mind().reasoningCore().languageGoals(3));
        context.append("\nThe speaker, ").append(heard.speakerName())
                .append(", says: ").append(heard.content());
        context.append("\nInterpret what the speaker means, not just the words. Compare it with "
                + "your memories and beliefs; identify uncertainty; consider whether an apology or "
                + "explanation resolves a conflict; and decide whether a feasible action is warranted. "
                + "Think privately and speak only the conclusion.");
        return new Prompt(system, context.toString());
    }

    private static Prompt buildInitiativePrompt(
            PACSubjectEntity subject,
            UUID peerId,
            String peerName
    ) {
        String identity = subject.getDisplayName().getString();
        String language = settings().language();
        Relationship relationship = subject.mind().relationshipWith(peerId);
        String system = """
                You are %s, a member of a small prehistoric tribe, speaking with %s.
                Decide whether there is something useful or meaningful to communicate.
                Prefer concrete topics from your own experience: a place you explored,
                resources or hazards you noticed, food or water, shelter, unfinished work,
                a plan that needs agreement, a disagreement or a concern about another
                member. You may ask for help, propose a plan, report a discovery, share
                a concern or discuss ordinary daily life. Do not announce the other
                person's mere presence and do not repeat stock greetings. Do not invent
                memories or facts. Privately consider your own evidence and relationship
                with the listener. If nothing is worth saying, return exactly [SILENCE].
                Speak one short, specific, natural sentence in %s. Never reveal hidden
                reasoning or add stage directions.
                """.formatted(identity, peerName, language, language);
        String user = "Your relationship with " + peerName
                + ": familiarity=" + format(relationship.familiarity())
                + ", trust=" + format(relationship.trust())
                + ", bond=" + format(relationship.bond())
                + ".\nCurrent shared tribal plan: " + tribePlanContext(subject)
                + "\nYour current activity: " + subject.describeCurrentAction(false)
                + "\nYour current destination: " + subject.describeCurrentDestination(false)
                + "\nItems you carry: " + subject.describeInventory()
                + "\nRecent personal memories:\n" + recentMemoryText(subject)
                + "\nEvidence-based current understanding:\n"
                + subject.mind().reasoningCore().languageContext(5)
                + "\nYour active cognitive questions:\n"
                + subject.mind().reasoningCore().languageGoals(3)
                + "\nChoose one useful, specific contribution to the conversation or [SILENCE].";
        return new Prompt(system, user);
    }

    private static String tribePlanContext(PACSubjectEntity subject) {
        if (subject != null && subject.level() instanceof ServerLevel level
                && PACTribeData.get(level.getServer()).memberIndex(subject.getUUID()) >= 0) {
            return PACTribeData.get(level.getServer()).planSummary();
        }
        return "No shared tribal plan is known.";
    }

    private static String recentMemoryText(PACSubjectEntity subject) {
        List<Experience> experiences = subject.mind().recentExperiences(MAX_PROMPT_MEMORY_ITEMS);
        if (experiences.isEmpty()) return "- No significant personal memories recorded yet.\n";
        StringBuilder result = new StringBuilder();
        for (Experience experience : experiences) {
            result.append("- ")
                    .append(experience.kind().name().toLowerCase(Locale.ROOT))
                    .append(": ")
                    .append(shorten(experience.concept(), 180))
                    .append('\n');
        }
        return result.toString();
    }

    private static String shorten(String text, int maxLength) {
        if (text == null) return "";
        String clean = text.replaceAll("[\\r\\n]+", " ").strip();
        return clean.length() <= maxLength ? clean : clean.substring(0, maxLength - 3) + "...";
    }

    private static String format(double value) {
        return String.format(Locale.ROOT, "%.2f", value);
    }

    private static boolean isServerThread(PACSubjectEntity subject) {
        return subject.level() instanceof ServerLevel level
                && !level.isClientSide && level.getServer().isSameThread();
    }

    static boolean isLoopbackEndpoint(String value) {
        try {
            URI uri = URI.create(value);
            if (!"http".equalsIgnoreCase(uri.getScheme())
                    && !"https".equalsIgnoreCase(uri.getScheme())) return false;
            String host = uri.getHost();
            return host != null && (host.equalsIgnoreCase("localhost")
                    || host.equals("127.0.0.1") || host.equals("::1"));
        } catch (IllegalArgumentException exception) {
            return false;
        }
    }

    public static boolean isSubjectBusy(UUID subjectId) {
        return subjectId != null && ACTIVE_SUBJECTS.containsKey(subjectId);
    }

    public static CompletableFuture<String> testConnection() {
        Prompt prompt = new Prompt(
                "You are testing the local PAC conversational model transport. Reply with exactly PAC_OK and no other text.",
                "Reply exactly PAC_OK. /no_think"
        );
        return submit(UUID.randomUUID(), prompt);
    }

    public static CompletableFuture<String> startLocalServer(boolean force) {
        Settings current = settings();
        if (!current.enabled()) {
            return CompletableFuture.failedFuture(
                    new IllegalStateException("Enable the PAC language model in config/pac/language.json first."));
        }
        return PACLanguageServerManager.start(current.endpoint(), force);
    }

    public static String statusLine() {
        Settings current = settings();
        return "PAC language model: " + (current.enabled() ? "enabled" : "disabled")
                + " | language=" + current.language()
                + " | endpoint=" + current.endpoint()
                + " | autoStart=" + current.autoStart()
                + " | local server=" + PACLanguageServerManager.status(current.endpoint())
                + " | transport=HTTP/1.1"
                + " | active subjects=" + ACTIVE_SUBJECTS.size()
                + " | queued requests=" + WORKER.getQueue().size();
    }

    public static String setLanguage(String requestedLanguage) {
        String language = normalizeLanguage(requestedLanguage);
        Settings current = settings();
        Settings updated = new Settings(
                current.enabled(), current.autoStart(), current.endpoint(), current.model(),
                current.maxTokens(), current.timeoutSeconds(), language
        );
        Path path = FMLPaths.CONFIGDIR.get().resolve("pac").resolve("language.json");
        try {
            Files.createDirectories(path.getParent());
            Files.writeString(path, GSON.toJson(updated) + System.lineSeparator(),
                    StandardCharsets.UTF_8);
        } catch (IOException exception) {
            throw new IllegalStateException("Could not save PAC language settings.", exception);
        }
        settings = updated;
        return statusLine();
    }

    static String normalizeLanguage(String value) {
        if (value == null) throw new IllegalArgumentException("Language must be English or Russian.");
        return switch (value.strip().toLowerCase(Locale.ROOT)) {
            case "english", "en" -> "English";
            case "russian", "ru" -> "Russian";
            default -> throw new IllegalArgumentException("Supported PAC conversation languages: English, Russian.");
        };
    }

    public static String reloadSettings() {
        settings = readSettings();
        return statusLine();
    }

    private static Settings settings() {
        Settings current = settings;
        if (current != null) return current;
        synchronized (PACLanguageRuntime.class) {
            if (settings == null) settings = readSettings();
            return settings;
        }
    }

    private static Settings readSettings() {
        Path path = FMLPaths.CONFIGDIR.get().resolve("pac").resolve("language.json");
        try {
            Files.createDirectories(path.getParent());
            if (!Files.exists(path)) {
                Settings defaults = new Settings(
                        true,
                        true,
                        "http://127.0.0.1:8080/v1/chat/completions",
                        "pac-local",
                        192,
                        60,
                        "English"
                );
                Files.writeString(path, GSON.toJson(defaults) + System.lineSeparator(),
                        StandardCharsets.UTF_8);
                return defaults;
            }
            JsonObject json = JsonParser.parseString(
                    Files.readString(path, StandardCharsets.UTF_8)).getAsJsonObject();
            boolean enabled = json.has("enabled") && json.get("enabled").getAsBoolean();
            boolean autoStart = !json.has("autoStart") || json.get("autoStart").getAsBoolean();
            String endpoint = json.has("endpoint") ? json.get("endpoint").getAsString()
                    : "http://127.0.0.1:8080/v1/chat/completions";
            String model = json.has("model") ? json.get("model").getAsString() : "pac-local";
            int maxTokens = json.has("maxTokens") ? json.get("maxTokens").getAsInt() : 192;
            int timeout = json.has("timeoutSeconds") ? json.get("timeoutSeconds").getAsInt() : 60;
            String language = json.has("language")
                    ? normalizeLanguageOrDefault(json.get("language").getAsString()) : "English";
            if (maxTokens < 24 || maxTokens > 256) maxTokens = 192;
            if (timeout < 5 || timeout > 180) timeout = 60;
            return new Settings(enabled, autoStart, endpoint, model, maxTokens, timeout, language);
        } catch (Exception exception) {
            LOGGER.error("Could not read PAC language settings at {}: {}", path, exception.toString());
            return new Settings(
                    false,
                    true,
                    "http://127.0.0.1:8080/v1/chat/completions",
                    "pac-local",
                    192,
                    60,
                    "English"
            );
        }
    }

    private static String normalizeLanguageOrDefault(String value) {
        try {
            return normalizeLanguage(value);
        } catch (IllegalArgumentException ignored) {
            return "English";
        }
    }

    private record Prompt(String system, String user) {
    }

    private record Settings(
            boolean enabled,
            boolean autoStart,
            String endpoint,
            String model,
            int maxTokens,
            int timeoutSeconds,
            String language
    ) {
    }

    private static final class DaemonFactory implements ThreadFactory {
        @Override
        public Thread newThread(Runnable runnable) {
            Thread thread = new Thread(runnable, "PAC-Language-Worker");
            thread.setDaemon(true);
            return thread;
        }
    }
}
