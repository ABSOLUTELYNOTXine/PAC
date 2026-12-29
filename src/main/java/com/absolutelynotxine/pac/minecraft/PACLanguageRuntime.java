package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.communication.SpeechMessage;
import com.absolutelynotxine.pac.core.Experience;
import com.absolutelynotxine.pac.core.Relationship;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import net.minecraft.server.level.ServerLevel;
import net.minecraftforge.fml.loading.FMLPaths;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.UUID;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;

/**
 * PAC conversational language bridge.
 *
 * Text generation uses a compact SmolLM2-135M-Instruct base model, locally
 * fine-tuned on original PAC tribe dialogue and exported to INT4 ONNX Runtime
 * GenAI format. The model and native inference runtime are embedded in the Forge
 * JAR; no hosted service or external model server is used. Each subject supplies
 * its own memories, relationships and persisted recent conversation context.
 */
public final class PACLanguageRuntime {
    private static final Logger LOGGER = LogManager.getLogger();
    private static final Gson GSON = new GsonBuilder().disableHtmlEscaping().create();
    private static final String SILENCE = "[SILENCE]";
    private static final String GROUNDING_RULES = """
            Do not assume that an object or structure exists just because it is common in a prehistoric tribe or camp.
            ACTIVITY describes what you are doing; PLAN describes intentions, not proof that a place or object exists.
            INVENTORY describes carried items. VISIBLE_COLLECTIBLE_ITEM=none means no pickup target was confirmed, not that the whole scene was scanned.
            Only state that a nearby object is present when direct recent perception or a clearly first-person memory explicitly confirms it.
            A player's or peer's statement is a report, not your own observation. Do not turn it into "I saw" or a confirmed fact.
            If something is unknown, say so or ask where it is. Never invent a campfire, shelter, workbench, cooking place or other familiar prop.
            """;
    private static final Pattern PARTIAL_REPLY_PATTERN = Pattern.compile(
            "\"reply\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\])*)\"");
    private static final Pattern PARTIAL_ACTION_PATTERN = Pattern.compile(
            "\"action\"\\s*:\\s*\"(NONE|FOLLOW_SPEAKER|STOP|COLLECT_VISIBLE_ITEM)\"",
            Pattern.CASE_INSENSITIVE);
    private static final String TURN_OUTPUT_CONTRACT = """
            TASK=reply-json
            OUTPUT=Return exactly one JSON object with these four string fields in this order: action, report_person, report_sentiment, reply.
            The action field must contain exactly one of these values: NONE, FOLLOW_SPEAKER, STOP, COLLECT_VISIBLE_ITEM.
            Actions are immediate behavior decisions you accept and intend to carry out now, not labels for every request mentioned in the message.
            For incoming messages:
            - FOLLOW_SPEAKER means leave this spot and accompany the speaker or travel with them. Choose it only when the speaker clearly asks you to come along, follow them, or move together.
            - STOP means remain at the current position and stop moving. Choose it only for a direct instruction to wait here, stay here, hold position, or stop moving. It does not mean avoid an area, stand behind something, or walk to a named place.
            - COLLECT_VISIBLE_ITEM means pick up an item. Choose it only when the message explicitly asks for pickup and VISIBLE_COLLECTIBLE_ITEM names a real visible item in the supplied context.
            - NONE means ordinary conversation, questions, observations, warnings, suggestions, plans, or a request you decline or defer. You may refuse or postpone a request when your own plans, safety, needs, or context give you a reason.
            Use NONE when the request is ambiguous, the requested target is not visible, or the context does not support the action. The selected action must agree with the decision expressed in the reply. Do not infer an action from a reply you are writing.
            The reply field must always be one plain JSON string containing one or two short natural spoken sentences. Never put an object, array, action label, or second JSON structure inside reply. For incoming messages, answer naturally and do not use [SILENCE].
            Set report_person only when deliberately passing on a grounded warning about a named person; use that person's exact name. Otherwise use an empty string.
            Set report_sentiment to negative only for a grounded warning about that named person. Otherwise use neutral and an empty report_person.
            Do not add Markdown, explanations, extra fields, or text before or after the JSON object.
            """;
    private static final String INITIATIVE_OUTPUT_CONTRACT = """
            TASK=reply-json
            OUTPUT=Return exactly one JSON object with these four string fields in this order: action, report_person, report_sentiment, reply.
            For peer-to-peer initiative, the action field must always be NONE.
            The reply field must always be one plain JSON string. Use one or two short natural spoken sentences when you have something useful to share that is grounded in personal memory, recent conversation, current activity, or current perception.
            Use exactly [SILENCE] only when there is no useful grounded information to share. Do not invent an update just to fill the reply.
            Set report_person only when deliberately passing on a grounded warning about a named person; use that person's exact name. Otherwise use an empty string.
            Set report_sentiment to negative only for a grounded warning about that named person. Otherwise use neutral and an empty report_person.
            Do not put an object or nested JSON inside reply. Do not add Markdown, explanations, extra fields, or text before or after the JSON object.
            """;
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

    private PACLanguageRuntime() {
    }

    public static CompletableFuture<String> generateReply(PACSubjectEntity subject, SpeechMessage heard) {
        return generateTurn(subject, heard).thenApply(LanguageTurn::reply);
    }

    public static CompletableFuture<String> generateInitiative(
            PACSubjectEntity subject, PACSubjectEntity peer) {
        return generateInitiativeTurn(subject, peer).thenApply(LanguageTurn::reply);
    }

    public static CompletableFuture<String> generateInitiative(
            PACSubjectEntity subject, UUID peerId, String peerName) {
        return generateInitiativeTurn(subject, peerId, peerName).thenApply(LanguageTurn::reply);
    }

    /** Keeps the model's structured report metadata available to peer dialogue. */
    public static CompletableFuture<LanguageTurn> generateInitiativeTurn(
            PACSubjectEntity subject, PACSubjectEntity peer) {
        if (peer == null || peer == subject || !peer.isAlive()
                || subject == null || subject.level() != peer.level()) {
            return CompletableFuture.failedFuture(
                    new IllegalArgumentException("Proactive peer language requires two living subjects in one server level."));
        }
        return generateInitiativeTurn(subject, peer.getUUID(), peer.getDisplayName().getString());
    }

    /** Structured initiative overload used by the social network. */
    public static CompletableFuture<LanguageTurn> generateInitiativeTurn(
            PACSubjectEntity subject, UUID peerId, String peerName) {
        if (subject == null || peerId == null || peerId.equals(subject.getUUID())
                || peerName == null || peerName.isBlank()
                || !subject.isAlive() || !isServerThread(subject)) {
            return CompletableFuture.failedFuture(
                    new IllegalArgumentException("Proactive language requires a valid nearby addressee."));
        }
        return submit(subject.getUUID(), buildInitiativePrompt(subject, peerId, peerName))
                .thenApply(PACLanguageRuntime::parseLanguageTurn);
    }

    public enum ActionIntent {
        NONE,
        FOLLOW_SPEAKER,
        STOP,
        COLLECT_VISIBLE_ITEM
    }

    public record LanguageTurn(
            String reply,
            ActionIntent action,
            String reportPerson,
            boolean negativeSocialReport,
            UUID visibleItemTargetId
    ) {
        public LanguageTurn {
            reply = sanitizeGeneratedText(reply);
            if (Set.of("undefined", "null", "n/a", "tbd", "placeholder")
                    .contains(reply.strip().toLowerCase(Locale.ROOT))) {
                // Preserve a valid action, but never speak a model/data placeholder.
                reply = SILENCE;
            }
            if (reply.length() > MAX_REPLY_CHARS) {
                reply = reply.substring(0, MAX_REPLY_CHARS).stripTrailing();
            }
            action = action == null ? ActionIntent.NONE : action;
            reportPerson = reportPerson == null ? "" : reportPerson.strip();
            if (reportPerson.length() > 64) reportPerson = reportPerson.substring(0, 64);
        }

        public LanguageTurn(
                String reply, ActionIntent action, String reportPerson, boolean negativeSocialReport) {
            this(reply, action, reportPerson, negativeSocialReport, null);
        }

        public LanguageTurn(String reply, ActionIntent action) {
            this(reply, action, "", false, null);
        }

        LanguageTurn withVisibleItemTarget(UUID targetId) {
            return new LanguageTurn(reply, action, reportPerson, negativeSocialReport, targetId);
        }

        /** A silent reply suppresses speech without erasing the separately parsed action. */
        public boolean shouldSpeak() {
            return !reply.isBlank() && !reply.equalsIgnoreCase(SILENCE);
        }

        public boolean hasAction() {
            return action != ActionIntent.NONE;
        }
    }

    /** Generate a PAC-native conversational reply and a bounded action proposal. */
    public static CompletableFuture<LanguageTurn> generateTurn(
            PACSubjectEntity subject, SpeechMessage heard) {
        if (subject == null || heard == null || !isServerThread(subject)) {
            return CompletableFuture.failedFuture(
                    new IllegalArgumentException("Language prompts must be captured on the subject's server thread."));
        }
        if (!subject.getUUID().equals(heard.recipientId())) {
            return CompletableFuture.failedFuture(
                    new IllegalArgumentException("A PAC subject may generate replies only for its addressed messages."));
        }
        // Capture prior dialogue first, then remember the new utterance before
        // asynchronous generation. This avoids feeding the same message twice.
        Prompt prompt = buildTurnPrompt(subject, heard);
        subject.conversationState().recordMessage(heard);
        return submit(subject.getUUID(), prompt)
                .thenApply(raw -> parseLanguageTurn(raw)
                        .withVisibleItemTarget(prompt.visibleItemTargetId()));
    }

    static LanguageTurn parseLanguageTurn(String raw) {
        String cleaned = sanitizeGeneratedText(raw);
        int firstBrace = cleaned.indexOf('{');
        int lastBrace = cleaned.lastIndexOf('}');
        if (firstBrace < 0) return new LanguageTurn(cleaned, ActionIntent.NONE);
        if (lastBrace <= firstBrace) return recoverPartialReply(cleaned);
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
            String reportPerson = object.has("report_person") && !object.get("report_person").isJsonNull()
                    ? object.get("report_person").getAsString().replaceAll("[\\r\\n]+", " ").strip()
                    : "";
            String reportSentiment = object.has("report_sentiment") && !object.get("report_sentiment").isJsonNull()
                    ? object.get("report_sentiment").getAsString().strip() : "neutral";
            boolean negativeReport = reportSentiment.equalsIgnoreCase("negative")
                    && !reportPerson.isBlank();
            return new LanguageTurn(sanitizeGeneratedText(reply), action, reportPerson, negativeReport);
        } catch (RuntimeException malformed) {
            LOGGER.warn("PAC language output did not match the structured turn contract.", malformed);
            return recoverPartialReply(cleaned);
        }
    }

    private static LanguageTurn recoverPartialReply(String generated) {
        ActionIntent recoveredAction = ActionIntent.NONE;
        Matcher actionMatcher = PARTIAL_ACTION_PATTERN.matcher(generated);
        if (actionMatcher.find()) {
            try {
                recoveredAction = ActionIntent.valueOf(
                        actionMatcher.group(1).strip().toUpperCase(Locale.ROOT));
            } catch (IllegalArgumentException ignored) {
                recoveredAction = ActionIntent.NONE;
            }
        }

        Matcher replyMatcher = PARTIAL_REPLY_PATTERN.matcher(generated);
        if (!replyMatcher.find()) return new LanguageTurn(SILENCE, recoveredAction);
        try {
            String quoted = "\"" + replyMatcher.group(1) + "\"";
            String reply = JsonParser.parseString(quoted).getAsString();
            return new LanguageTurn(sanitizeGeneratedText(reply), recoveredAction);
        } catch (RuntimeException malformedEscape) {
            return new LanguageTurn(SILENCE, recoveredAction);
        }
    }

    private static Prompt buildTurnPrompt(PACSubjectEntity subject, SpeechMessage heard) {
        Prompt base = buildReplyPrompt(subject, heard);
        return new Prompt(
                base.system() + TURN_OUTPUT_CONTRACT, "", base.visibleItemTargetId());
    }

    static String turnOutputContract() {
        return TURN_OUTPUT_CONTRACT;
    }

    private static CompletableFuture<String> submit(UUID subjectId, Prompt prompt) {
        Settings current = settings();
        if (!current.enabled()) {
            return CompletableFuture.failedFuture(
                    new IllegalStateException("PAC language faculty is disabled in config/pac/language.json."));
        }
        if (ACTIVE_SUBJECTS.putIfAbsent(subjectId, Boolean.TRUE) != null) {
            return CompletableFuture.failedFuture(
                    new IllegalStateException("This subject already has a PAC language request in flight."));
        }

        try {
            CompletableFuture<String> result = CompletableFuture.supplyAsync(
                    () -> request(current, prompt), WORKER);
            return result.whenComplete((ignored, failure) -> ACTIVE_SUBJECTS.remove(subjectId));
        } catch (RejectedExecutionException rejected) {
            ACTIVE_SUBJECTS.remove(subjectId);
            return CompletableFuture.failedFuture(
                    new IllegalStateException("PAC language request queue is full.", rejected));
        }
    }

    private static String request(Settings current, Prompt prompt) {
        String completeContext = prompt.system();
        if (!prompt.user().isBlank()) completeContext += "\n" + prompt.user();
        String generated = PACSmolLanguageModel.getInstance().generate(
                buildSpokenPersonaInstruction(), completeContext, current.maxOutputTokens());
        return sanitizeGeneratedText(generated);
    }

    private static String buildSpokenPersonaInstruction() {
        return """
                You are a real individual member of a small prehistoric tribe.
                Speak like a person talking to another person, not like an AI assistant,
                customer-support agent, narrator or lecturer. Use ordinary spoken English,
                contractions, natural pauses, short varied sentences, direct opinions,
                humour, mild teasing, uncertainty and disagreement when appropriate.
                You have your own memories and relationships. Do not say generic phrases
                such as "I can help with that" or "How may I assist you?". Do not repeat
                the player's words as a greeting. Discuss practical life, camp plans,
                resources, food, water, shelter, scouting, group work, worries and shared
                experiences. Never invent things you have not observed or been told.
                Treat a player's claim as a report, not proof. Remember who said it and
                distinguish what you personally saw from what another person told you.
                ACTIVITY describes current behaviour and PLAN describes intentions, not proof
                that objects or places exist. INVENTORY lists carried items; a missing pickup
                target is not a complete scan of the surroundings. Do not assume campfires,
                shelters, workbenches or cooking places from the prehistoric setting. When
                an object is not confirmed by direct perception or clear first-person memory,
                say you do not know or ask where it is instead of claiming it is present.
                Think privately before replying, but never reveal hidden reasoning.
                The user context contains an explicit output schema. Follow it exactly.
                """;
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
        // Do not cap the raw model payload here: structured JSON can exceed
        // the speech limit while its extracted reply is still perfectly valid.
        // The LanguageTurn constructor caps only the user-visible reply.
        return cleaned;
    }

    private static Prompt buildReplyPrompt(PACSubjectEntity subject, SpeechMessage heard) {
        Relationship relationship = subject.mind().relationshipWith(heard.speakerId());
        PACBehaviorController.VisibleCollectibleItem visibleItem = subject.nearestVisibleCollectible();
        StringBuilder context = new StringBuilder(1_200);
        context.append("[PAC_DIALOGUE_V1]\n")
                .append("SUBJECT=").append(subject.getDisplayName().getString()).append('\n')
                .append("LANGUAGE=").append(settings().language()).append('\n')
                .append("STYLE=Speak like a real tribe member, not a helpful assistant. Use ordinary spoken words, contractions, varied short turns, direct opinions, uncertainty, humour and natural disagreement. Do not lecture, narrate or offer generic help.\n")
                .append("GROUNDING_RULES=").append(GROUNDING_RULES.replaceAll("[\\r\\n]+", " ")).append('\n')
                .append("ACTIVITY=").append(shorten(subject.describeCurrentAction(), 48)).append('\n')
                .append("DESTINATION=").append(shorten(subject.describeCurrentDestination(), 40)).append('\n')
                .append("PLAN=").append(shorten(tribePlanContext(subject), 85)).append('\n')
                .append("INVENTORY=").append(shorten(subject.describeInventory(), 50)).append('\n')
                .append("VISIBLE_COLLECTIBLE_ITEM=")
                .append(visibleItem == null ? "none" : visibleItem.description()).append('\n')
                .append("RELATIONSHIP=").append(heard.speakerName())
                .append(", familiarity=").append(format(relationship.familiarity()))
                .append(", trust=").append(format(relationship.trust()))
                .append(", bond=").append(format(relationship.bond())).append('\n')
                .append("MEMORY=").append(shorten(recentMemoryText(subject), 120)).append('\n')
                .append("BELIEFS=").append(shorten(
                        subject.mind().reasoningCore().languageContext(5), 100)).append('\n')
                .append("QUESTIONS=").append(shorten(
                        subject.mind().reasoningCore().languageGoals(3), 70)).append('\n')
                .append("RECENT_CONVERSATION=").append(
                        subject.conversationState().promptContextExcluding(
                                heard.messageId(), PACConversationStateData.LANGUAGE_CONTEXT_MAX_CHARS
                        )).append('\n')
                .append("MESSAGE=").append(shorten(heard.content(), 140)).append('\n');
        return new Prompt(
                context.toString(), "",
                visibleItem == null ? null : visibleItem.entityId());
    }

    private static Prompt buildInitiativePrompt(
            PACSubjectEntity subject, UUID peerId, String peerName) {
        Relationship relationship = subject.mind().relationshipWith(peerId);
        StringBuilder context = new StringBuilder(1_000);
        context.append("[PAC_DIALOGUE_V1]\n")
                .append("SUBJECT=").append(subject.getDisplayName().getString()).append('\n')
                .append("LANGUAGE=").append(settings().language()).append('\n')
                .append("STYLE=Speak like a real tribe member, not a helpful assistant. Use ordinary spoken words, contractions, varied short turns, direct opinions, uncertainty, humour and natural disagreement. Do not lecture, narrate or offer generic help.\n")
                .append("GROUNDING_RULES=").append(GROUNDING_RULES.replaceAll("[\\r\\n]+", " ")).append('\n')
                .append("ACTIVITY=").append(shorten(subject.describeCurrentAction(), 90)).append('\n')
                .append("DESTINATION=").append(shorten(subject.describeCurrentDestination(), 90)).append('\n')
                .append("PLAN=").append(shorten(tribePlanContext(subject), 160)).append('\n')
                .append("INVENTORY=").append(shorten(subject.describeInventory(), 120)).append('\n')
                .append("VISIBLE_COLLECTIBLE_ITEM=").append(subject.describeNearestVisibleCollectible()).append('\n')
                .append("RELATIONSHIP=").append(peerName)
                .append(", familiarity=").append(format(relationship.familiarity()))
                .append(", trust=").append(format(relationship.trust()))
                .append(", bond=").append(format(relationship.bond())).append('\n')
                .append("MEMORY=").append(shorten(recentMemoryText(subject), 120)).append('\n')
                .append("BELIEFS=").append(shorten(
                        subject.mind().reasoningCore().languageContext(5), 100)).append('\n')
                .append("RECENT_CONVERSATION=").append(
                        subject.conversationState().promptContext(
                                PACConversationStateData.LANGUAGE_CONTEXT_MAX_CHARS
                        )).append('\n')
                .append("MESSAGE=Speak to ").append(peerName)
                .append(" only when you have something useful to discuss.\n")
                .append(INITIATIVE_OUTPUT_CONTRACT);
        return new Prompt(context.toString(), "");
    }

    static String groundingRules() {
        return GROUNDING_RULES;
    }

    static String initiativeOutputContract() {
        return INITIATIVE_OUTPUT_CONTRACT;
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
        if (experiences.isEmpty()) return "No significant personal memories recorded yet.";
        StringBuilder result = new StringBuilder();
        for (Experience experience : experiences) {
            result.append(experience.kind().name().toLowerCase(Locale.ROOT))
                    .append(": ").append(shorten(experience.concept(), 120)).append("; ");
        }
        return result.toString();
    }

    private static String shorten(String value, int maxLength) {
        if (value == null) return "";
        String clean = value.replaceAll("[\\r\\n]+", " ").strip();
        return clean.length() <= maxLength ? clean : clean.substring(0, maxLength - 3) + "...";
    }

    private static String format(double value) {
        return String.format(Locale.ROOT, "%.2f", value);
    }

    private static boolean isServerThread(PACSubjectEntity subject) {
        return subject.level() instanceof ServerLevel level
                && !level.isClientSide && level.getServer().isSameThread();
    }

    public static boolean isSubjectBusy(UUID subjectId) {
        return subjectId != null && ACTIVE_SUBJECTS.containsKey(subjectId);
    }

    public static CompletableFuture<String> testConnection() {
        Prompt prompt = new Prompt(
                "[PAC_DIALOGUE_V1]\nSUBJECT=PAC\nLANGUAGE=English\n"
                        + "MESSAGE=Say one short natural greeting.\nTASK=reply-json\n"
                        + "OUTPUT=Return JSON with action first, then report_person, report_sentiment and reply. "
                        + "Use action NONE, empty report_person and neutral report_sentiment.",
                "");
        return submit(UUID.randomUUID(), prompt)
                .thenApply(PACLanguageRuntime::parseLanguageTurn)
                .thenApply(LanguageTurn::reply);
    }

    /** Loads the embedded PAC SmolLM2 fine-tuned INT4 model into local GenAI runtime. */
    public static CompletableFuture<String> loadModel() {
        if (!settings().enabled()) {
            return CompletableFuture.failedFuture(
                    new IllegalStateException("Enable the PAC language faculty in config/pac/language.json first."));
        }
        return PACSmolLanguageModel.getInstance().loadAsync();
    }

    public static String statusLine() {
        Settings current = settings();
        return "PAC language faculty: " + (current.enabled() ? "enabled" : "disabled")
                + " | language=" + current.language()
                + " | model=" + PACSmolLanguageModel.getInstance().statusLine()
                + " | model weights are bundled locally"
                + " | active subjects=" + ACTIVE_SUBJECTS.size()
                + " | queued requests=" + WORKER.getQueue().size();
    }

    public static String setLanguage(String requestedLanguage) {
        String language = normalizeLanguage(requestedLanguage);
        Settings current = settings();
        Settings updated = new Settings(current.enabled(), current.maxOutputTokens(), language);
        saveSettings(updated);
        settings = updated;
        return statusLine();
    }

    static String normalizeLanguage(String value) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException("PAC subject dialogue is English-only.");
        }
        return switch (value.strip().toLowerCase(Locale.ROOT)) {
            case "english", "en" -> "English";
            default -> throw new IllegalArgumentException(
                    "PAC subject dialogue is English-only.");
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

    private static void saveSettings(Settings updated) {
        Path path = FMLPaths.CONFIGDIR.get().resolve("pac").resolve("language.json");
        try {
            Files.createDirectories(path.getParent());
            Files.writeString(path, GSON.toJson(updated) + System.lineSeparator(),
                    StandardCharsets.UTF_8);
        } catch (IOException exception) {
            throw new IllegalStateException("Could not save PAC language settings.", exception);
        }
    }

    private static Settings readSettings() {
        Path path = FMLPaths.CONFIGDIR.get().resolve("pac").resolve("language.json");
        try {
            Files.createDirectories(path.getParent());
            if (!Files.exists(path)) {
                Settings defaults = new Settings(true, 128, "English");
                saveSettings(defaults);
                return defaults;
            }
            JsonObject json = JsonParser.parseString(
                    Files.readString(path, StandardCharsets.UTF_8)).getAsJsonObject();
            boolean enabled = !json.has("enabled") || json.get("enabled").getAsBoolean();
            int maxOutputTokens = json.has("maxOutputTokens")
                    ? json.get("maxOutputTokens").getAsInt()
                    : json.has("maxTokens") ? json.get("maxTokens").getAsInt() : 128;
            if (maxOutputTokens < 32 || maxOutputTokens > 192) maxOutputTokens = 128;
            String language = json.has("language")
                    ? normalizeLanguageOrDefault(json.get("language").getAsString()) : "English";
            return new Settings(enabled, maxOutputTokens, language);
        } catch (Exception exception) {
            LOGGER.error("Could not read PAC language settings at {}: {}", path, exception.toString());
            return new Settings(false, 128, "English");
        }
    }

    private static String normalizeLanguageOrDefault(String value) {
        try {
            return normalizeLanguage(value);
        } catch (IllegalArgumentException ignored) {
            return "English";
        }
    }

    private record Prompt(String system, String user, UUID visibleItemTargetId) {
        private Prompt(String system, String user) {
            this(system, user, null);
        }
    }

    private record Settings(boolean enabled, int maxOutputTokens, String language) {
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
