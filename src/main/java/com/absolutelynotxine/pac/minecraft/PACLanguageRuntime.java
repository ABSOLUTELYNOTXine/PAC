package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.communication.SpeechMessage;
import com.absolutelynotxine.pac.core.Experience;
import com.absolutelynotxine.pac.core.Relationship;
import com.absolutelynotxine.pac.core.PACMind;
import com.absolutelynotxine.pac.core.PACReasoningCore;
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
            MEMORY entries named unimplemented_intent_proposal are past proposals, not proof that an action was attempted, completed, possible or accepted by another subject.
            ATTENTION is your current internal focus, not proof that an object, place or event exists in the world.
            AFFECT and MOTIVATION are bounded internal computational signals. They may inform what deserves attention but are not external facts, commands or proof of human-like feelings.
            QUESTIONS lists unresolved cognitive goals and intentions; an adopted goal is still a goal, not proof it has been attempted or completed.
            If something is unknown, say so or ask where it is. Never invent a campfire, shelter, workbench, cooking place or other familiar prop.
            """;
    private static final Pattern PARTIAL_REPLY_PATTERN = Pattern.compile(
            "\"reply\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\])*)\"");
    private static final Pattern PARTIAL_ACTION_PATTERN = Pattern.compile(
            "\"action\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\]){1,256})\"",
            Pattern.CASE_INSENSITIVE);
    private static final Pattern PARTIAL_INTENT_DECISION_PATTERN = Pattern.compile(
            "\"intent_decision\"\\s*:\\s*\"(NONE|PROPOSE|ADOPT|ABANDON|REVISE)\"",
            Pattern.CASE_INSENSITIVE);
    private static final Pattern PARTIAL_REVIEWED_INTENT_PATTERN = Pattern.compile(
            "\"reviewed_intent\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\]){1,512})\"",
            Pattern.CASE_INSENSITIVE);
    private static final Pattern PARTIAL_REVISED_INTENT_PATTERN = Pattern.compile(
            "\"revised_intent\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\]){1,512})\"",
            Pattern.CASE_INSENSITIVE);
    private static final String TURN_OUTPUT_CONTRACT = """
            TASK=reply-json
            OUTPUT=Return exactly one JSON object with these seven string fields in this order: action, intent_decision, reviewed_intent, revised_intent, report_person, report_sentiment, reply.
            intent_decision must be NONE, ADOPT, ABANDON or REVISE. Use NONE when no existing proposal is being reviewed.
            reviewed_intent must exactly match one entry in INTENTIONS. Use an empty string when intent_decision is NONE. Never invent a review target.
            revised_intent must contain a new concise intention only when intent_decision is REVISE; otherwise use an empty string.
            ADOPT makes the selected proposal a continuing personal goal, not an instruction to execute it. ADOPT is valid only for an entry whose status is CONSIDERED. For status=ADOPTED, do not choose ADOPT again; choose ABANDON, REVISE or NONE. ABANDON stops pursuing it while preserving its history. REVISE abandons the previous wording and stores the replacement as a new proposal.
            Review fields describe a decision about an existing intention. The action field remains your immediate intention for this turn.
            The action field is a short free-form description of your immediate intention, or a concise label when that is clearer. It is not a closed enumeration and does not have to use a special naming format.
            Use NONE when you have no immediate action you currently intend to take. The existing Minecraft adapter recognizes FOLLOW_SPEAKER, STOP and COLLECT_VISIBLE_ITEM. These are implemented capabilities, not a limit on the intentions you may express.
            When a different grounded intention better describes what you choose, describe it naturally, for example "move closer to the river", "craft an oak door", "warn Flint about the cave" or "retreat toward the others". These examples are illustrative, not exhaustive. Use your own concise wording rather than forcing a new intention into an unrelated existing label.
            Intention descriptions are proposals expressing your own current decision, not permission to execute arbitrary game effects. The runtime maps only the already implemented Minecraft capabilities. Any other intention description is preserved for later interpretation and is never converted to another action by guessing.
            For incoming messages:
            - FOLLOW_SPEAKER means leave this spot and accompany the speaker or travel with them. Choose it only when you independently decide to accompany them.
            - STOP means remain at the current position and stop moving. Choose it only when you decide to hold your position.
            - COLLECT_VISIBLE_ITEM means pick up an item. Choose it only when you decide to collect the real visible item named in the supplied context.
            - NONE means no immediate mapped or newly proposed action is being taken. It does not mean agreement, obedience or acceptance.
            Choose an intention based on the whole context, your current plans, needs, observations and relationships. You may accept, refuse, postpone or reinterpret a request. The selected intention must agree with the decision expressed in the reply. Do not infer an intention merely from a request or from a phrase you are writing.
            The reply field must be one plain JSON string containing one or two short natural spoken sentences, or exactly [SILENCE] when you deliberately choose not to speak. Silence is a valid communicative choice, not a fallback for uncertainty, missing context or malformed output. A silent turn may still carry an independent intention.
            Never put an object, array, action label, or second JSON structure inside reply.
            Set report_person only when deliberately passing on a grounded warning about a named person; use that person's exact name. Otherwise use an empty string.
            Set report_sentiment to negative only for a grounded warning about that named person. Otherwise use neutral and an empty report_person.
            Do not add Markdown, explanations, extra fields, or text before or after the JSON object.
            """;
    private static final String INITIATIVE_OUTPUT_CONTRACT = """
            TASK=reply-json
            OUTPUT=Return exactly one JSON object with these seven string fields in this order: action, intent_decision, reviewed_intent, revised_intent, report_person, report_sentiment, reply.
            intent_decision must be NONE, ADOPT, ABANDON or REVISE. Use NONE when no existing proposal is being reviewed.
            reviewed_intent must exactly match one entry in INTENTIONS. Use an empty string when intent_decision is NONE. Never invent a review target.
            revised_intent must contain a new concise intention only when intent_decision is REVISE; otherwise use an empty string.
            ADOPT makes the selected proposal a continuing personal goal, not an instruction to execute it. ADOPT is valid only for an entry whose status is CONSIDERED. For status=ADOPTED, do not choose ADOPT again; choose ABANDON, REVISE or NONE. ABANDON stops pursuing it while preserving its history. REVISE abandons the previous wording and stores the replacement as a new proposal.
            Review fields describe a decision about an existing intention. The action field remains your immediate intention for this turn.
            The action field may contain a short, free-form description of an intention you independently choose, or NONE when you have no immediate intention. The known Minecraft actions are not an exhaustive vocabulary. New descriptions are proposals and are retained without being executed by guesswork.
            The reply field must be one plain JSON string. Use one or two short natural spoken sentences when you have something useful to share that is grounded in personal memory, recent conversation, current activity, or current perception.
            Use exactly [SILENCE] when you deliberately choose not to speak or have no useful grounded information to share. Do not invent an update just to fill the reply. Silence does not erase an independently selected intention.
            Set report_person only when deliberately passing on a grounded warning about a named person; use that person's exact name. Otherwise use an empty string.
            Set report_sentiment to negative only for a grounded warning about that named person. Otherwise use neutral and an empty report_person.
            Do not put an object or nested JSON inside reply. Do not add Markdown, explanations, extra fields, or text before or after the JSON object.
            """;
    private static final String INTERNAL_REVIEW_OUTPUT_CONTRACT = """
            TASK=reply-json
            OUTPUT=Return exactly one JSON object with these seven string fields in this order: action, intent_decision, reviewed_intent, revised_intent, report_person, report_sentiment, reply.
            This is private internal deliberation. It is not a message to a player or another subject.
            action must be exactly NONE. Do not select a motor action or propose a new immediate action during this review.
            intent_decision must be NONE, PROPOSE, ADOPT, ABANDON or REVISE.
            Use NONE when no change is warranted. Use PROPOSE when you independently form one new personal intention; leave reviewed_intent empty and place the new wording in revised_intent.
            For ADOPT, ABANDON or REVISE, reviewed_intent must exactly match one entry in INTENTIONS. Never invent a review target.
            For REVISE, revised_intent contains the replacement wording. For PROPOSE, it contains a new intention that was not previously listed. For NONE, ADOPT and ABANDON, it must be empty unless REVISE or PROPOSE is selected.
            ADOPT is valid only for status=CONSIDERED and means retain the intention as a personal goal, not execute it. For status=ADOPTED, do not choose ADOPT again. ABANDON ends pursuit while preserving history. REVISE replaces the old wording with a new proposal.
            PROPOSE is allowed even when INTENTIONS is empty. Use it only when current needs, memory, uncertainty or motivation give you a grounded reason to form a new goal. Do not invent a world fact. A proposal is a considered intention, not an attempted or completed action.
            Review an existing goal or form a new one only when your own current priorities, available evidence, or recent experience give you a reason. Do not manufacture a change merely because a review was requested.
            reply must be exactly [SILENCE]. This review is private and must never produce spoken text.
            report_person must be empty and report_sentiment must be neutral.
            Never add Markdown, explanations, extra fields, or text outside the JSON object.
            """;
    private static final int MAX_PROMPT_MEMORY_ITEMS = 8;
    private static final int INTERNAL_REVIEW_MAX_OUTPUT_TOKENS = 192;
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
        Prompt prompt = buildInitiativePrompt(subject, peerId, peerName);
        return submit(subject.getUUID(), prompt)
                .thenApply(raw -> parseLanguageTurn(raw)
                        .withVisibleItemTarget(prompt.visibleItemTargetId()));
    }

    /**
     * Runs a private intention review without creating a social message.
     * The caller applies only the structured review decision; action and reply
     * fields are intentionally ignored by the internal-deliberation coordinator.
     */
    public static CompletableFuture<LanguageTurn> generateInternalReviewTurn(
            PACSubjectEntity subject
    ) {
        if (subject == null || !subject.isAlive() || !isServerThread(subject)) {
            return CompletableFuture.failedFuture(
                    new IllegalArgumentException("Internal intention review must be captured on the subject's server thread."));
        }
        Prompt prompt = buildInternalReviewPrompt(subject);
        return submit(subject.getUUID(), prompt)
                .thenApply(PACLanguageRuntime::parseLanguageTurn)
                .thenApply(PACLanguageRuntime::sanitizeInternalReviewTurn);
    }

    static LanguageTurn sanitizeInternalReviewTurn(LanguageTurn generated) {
        if (generated == null) {
            return new LanguageTurn(SILENCE, ActionIntent.NONE, "", "", false, null);
        }
        return new LanguageTurn(
                SILENCE,
                ActionIntent.NONE,
                "",
                "",
                false,
                null,
                generated.intentionReview()
        );
    }

    /**
     * Minecraft actions that currently have executable adapters.
     * This enum is not the model's intention vocabulary; unmapped proposals
     * are preserved separately in LanguageTurn.
     */
    public enum ActionIntent {
        NONE,
        FOLLOW_SPEAKER,
        STOP,
        COLLECT_VISIBLE_ITEM
    }

    public record IntentionReview(
            PACReasoningCore.IntentionReviewDecision decision,
            String reviewedIntent,
            String revisedIntent
    ) {
        public IntentionReview {
            decision = decision == null
                    ? PACReasoningCore.IntentionReviewDecision.NONE : decision;
            reviewedIntent = normalizeReviewIntent(reviewedIntent);
            revisedIntent = normalizeReviewIntent(revisedIntent);
            boolean valid = switch (decision) {
                case NONE -> reviewedIntent.isBlank() && revisedIntent.isBlank();
                case PROPOSE -> reviewedIntent.isBlank() && !revisedIntent.isBlank();
                case ADOPT, ABANDON -> !reviewedIntent.isBlank() && revisedIntent.isBlank();
                case REVISE -> !reviewedIntent.isBlank() && !revisedIntent.isBlank()
                        && !reviewedIntent.equalsIgnoreCase(revisedIntent);
            };
            if (!valid) {
                decision = PACReasoningCore.IntentionReviewDecision.NONE;
                reviewedIntent = "";
                revisedIntent = "";
            }
        }

        static IntentionReview none() {
            return new IntentionReview(PACReasoningCore.IntentionReviewDecision.NONE, "", "");
        }

        public boolean hasDecision() {
            return decision != PACReasoningCore.IntentionReviewDecision.NONE;
        }
    }

    public record LanguageTurn(
            String reply,
            ActionIntent action,
            String unmappedIntent,
            String reportPerson,
            boolean negativeSocialReport,
            UUID visibleItemTargetId,
            IntentionReview intentionReview
    ) {
        public LanguageTurn {
            reply = sanitizeGeneratedText(reply);
            if (Set.of("undefined", "null", "n/a", "tbd", "placeholder")
                    .contains(reply.strip().toLowerCase(Locale.ROOT))) {
                reply = SILENCE;
            }
            if (reply.length() > MAX_REPLY_CHARS) {
                reply = reply.substring(0, MAX_REPLY_CHARS).stripTrailing();
            }
            action = action == null ? ActionIntent.NONE : action;
            unmappedIntent = normalizeIntentText(unmappedIntent);
            if (unmappedIntent.equalsIgnoreCase("NONE") || isExecutableIntent(unmappedIntent)) {
                unmappedIntent = "";
            }
            reportPerson = reportPerson == null ? "" : reportPerson.strip();
            if (reportPerson.length() > 64) reportPerson = reportPerson.substring(0, 64);
            intentionReview = intentionReview == null ? IntentionReview.none() : intentionReview;
        }

        public LanguageTurn(
                String reply, ActionIntent action, String unmappedIntent, String reportPerson,
                boolean negativeSocialReport, UUID visibleItemTargetId) {
            this(reply, action, unmappedIntent, reportPerson,
                    negativeSocialReport, visibleItemTargetId, IntentionReview.none());
        }

        public LanguageTurn(
                String reply, ActionIntent action, String reportPerson,
                boolean negativeSocialReport, UUID visibleItemTargetId) {
            this(reply, action, "", reportPerson, negativeSocialReport, visibleItemTargetId,
                    IntentionReview.none());
        }

        public LanguageTurn(
                String reply, ActionIntent action, String reportPerson, boolean negativeSocialReport) {
            this(reply, action, "", reportPerson, negativeSocialReport, null);
        }

        public LanguageTurn(String reply, ActionIntent action) {
            this(reply, action, "", "", false, null);
        }

        LanguageTurn withVisibleItemTarget(UUID targetId) {
            return new LanguageTurn(
                    reply, action, unmappedIntent, reportPerson,
                    negativeSocialReport, targetId, intentionReview);
        }

        /** A silent reply suppresses speech without erasing the separately parsed action. */
        public boolean shouldSpeak() {
            return !reply.isBlank() && !reply.equalsIgnoreCase(SILENCE);
        }

        public boolean hasUnmappedIntent() {
            return !unmappedIntent.isBlank();
        }

        public boolean hasIntentionReview() {
            return intentionReview.hasDecision();
        }

        public boolean hasAction() {
            return action != ActionIntent.NONE;
        }
    }

    /** Generate a PAC-native conversational reply and an open-vocabulary intention proposal. */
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
            String actionText = object.has("action") && !object.get("action").isJsonNull()
                    ? normalizeIntentText(object.get("action").getAsString()) : "";
            ActionIntent action = executableAction(actionText);
            String unmappedIntent = action == ActionIntent.NONE && !actionText.isBlank()
                    && !actionText.equalsIgnoreCase("NONE") ? actionText : "";
            String reportPerson = object.has("report_person") && !object.get("report_person").isJsonNull()
                    ? object.get("report_person").getAsString().replaceAll("[\\r\\n]+", " ").strip()
                    : "";
            String reportSentiment = object.has("report_sentiment") && !object.get("report_sentiment").isJsonNull()
                    ? object.get("report_sentiment").getAsString().strip() : "neutral";
            boolean negativeReport = reportSentiment.equalsIgnoreCase("negative")
                    && !reportPerson.isBlank();
            IntentionReview intentionReview = parseIntentionReview(object);
            return new LanguageTurn(
                    sanitizeGeneratedText(reply), action, unmappedIntent,
                    reportPerson, negativeReport, null, intentionReview);
        } catch (RuntimeException malformed) {
            LOGGER.warn("PAC language output did not match the structured turn contract.", malformed);
            return recoverPartialReply(cleaned);
        }
    }

    private static LanguageTurn recoverPartialReply(String generated) {
        ActionIntent recoveredAction = ActionIntent.NONE;
        String recoveredUnmappedIntent = "";
        Matcher actionMatcher = PARTIAL_ACTION_PATTERN.matcher(generated);
        if (actionMatcher.find()) {
            String actionText;
            try {
                actionText = normalizeIntentText(
                        JsonParser.parseString("\"" + actionMatcher.group(1) + "\"").getAsString());
            } catch (RuntimeException malformedAction) {
                actionText = "";
            }
            recoveredAction = executableAction(actionText);
            if (recoveredAction == ActionIntent.NONE && !actionText.isBlank()
                    && !actionText.equalsIgnoreCase("NONE")) {
                recoveredUnmappedIntent = actionText;
            }
        }

        IntentionReview recoveredReview = recoverPartialIntentionReview(generated);
        Matcher replyMatcher = PARTIAL_REPLY_PATTERN.matcher(generated);
        if (!replyMatcher.find()) {
            return new LanguageTurn(
                    SILENCE, recoveredAction, recoveredUnmappedIntent, "", false, null, recoveredReview);
        }
        try {
            String quoted = "\"" + replyMatcher.group(1) + "\"";
            String reply = JsonParser.parseString(quoted).getAsString();
            return new LanguageTurn(
                    sanitizeGeneratedText(reply), recoveredAction,
                    recoveredUnmappedIntent, "", false, null, recoveredReview);
        } catch (RuntimeException malformedEscape) {
            return new LanguageTurn(
                    SILENCE, recoveredAction, recoveredUnmappedIntent, "", false, null, recoveredReview);
        }
    }

    private static String normalizeIntentText(String value) {
        if (value == null) return "";
        String normalized = value.replaceAll("[\\r\\n\\t]+", " ")
                .replaceAll("[\\p{Cc}&&[^ ]]", " ")
                .replaceAll("\\s{2,}", " ")
                .strip();
        if (normalized.length() > 256) {
            normalized = normalized.substring(0, 256).stripTrailing();
        }
        return normalized;
    }

    private static String normalizeReviewIntent(String value) {
        String normalized = normalizeIntentText(value);
        return normalized.length() > 240 ? normalized.substring(0, 240).stripTrailing() : normalized;
    }

    private static IntentionReview parseIntentionReview(JsonObject object) {
        try {
            String rawDecision = object.has("intent_decision") && !object.get("intent_decision").isJsonNull()
                    ? object.get("intent_decision").getAsString().strip() : "NONE";
            PACReasoningCore.IntentionReviewDecision decision =
                    PACReasoningCore.IntentionReviewDecision.valueOf(rawDecision.toUpperCase(Locale.ROOT));
            String reviewed = object.has("reviewed_intent") && !object.get("reviewed_intent").isJsonNull()
                    ? object.get("reviewed_intent").getAsString() : "";
            String revised = object.has("revised_intent") && !object.get("revised_intent").isJsonNull()
                    ? object.get("revised_intent").getAsString() : "";
            return new IntentionReview(decision, reviewed, revised);
        } catch (RuntimeException malformedReview) {
            return IntentionReview.none();
        }
    }

    private static IntentionReview recoverPartialIntentionReview(String generated) {
        Matcher decisionMatcher = PARTIAL_INTENT_DECISION_PATTERN.matcher(generated);
        if (!decisionMatcher.find()) return IntentionReview.none();
        PACReasoningCore.IntentionReviewDecision decision;
        try {
            decision = PACReasoningCore.IntentionReviewDecision.valueOf(
                    decisionMatcher.group(1).toUpperCase(Locale.ROOT));
        } catch (IllegalArgumentException malformedDecision) {
            return IntentionReview.none();
        }
        String reviewed = recoverPartialJsonString(generated, PARTIAL_REVIEWED_INTENT_PATTERN);
        String revised = recoverPartialJsonString(generated, PARTIAL_REVISED_INTENT_PATTERN);
        return new IntentionReview(decision, reviewed, revised);
    }

    private static String recoverPartialJsonString(String generated, Pattern pattern) {
        Matcher matcher = pattern.matcher(generated);
        if (!matcher.find()) return "";
        try {
            return JsonParser.parseString("\"" + matcher.group(1) + "\"").getAsString();
        } catch (RuntimeException malformedString) {
            return "";
        }
    }

    private static boolean isExecutableIntent(String value) {
        if (value == null || value.isBlank()) return false;
        try {
            ActionIntent.valueOf(value.strip().toUpperCase(Locale.ROOT));
            return true;
        } catch (IllegalArgumentException unknownIntent) {
            return false;
        }
    }

    private static ActionIntent executableAction(String value) {
        if (value == null || value.isBlank()) return ActionIntent.NONE;
        try {
            return ActionIntent.valueOf(value.strip().toUpperCase(Locale.ROOT));
        } catch (IllegalArgumentException unmapped) {
            return ActionIntent.NONE;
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
        int maxOutputTokens = prompt.maxOutputTokens() > 0
                ? prompt.maxOutputTokens() : current.maxOutputTokens();
        String persona = prompt.system().contains("MODE=private-intention-review")
                ? buildInternalReviewPersonaInstruction()
                : buildSpokenPersonaInstruction();
        String generated = PACSmolLanguageModel.getInstance().generate(
                persona, completeContext, maxOutputTokens);
        return sanitizeGeneratedText(generated);
    }

    private static String buildInternalReviewPersonaInstruction() {
        return """
                You are an individual PAC tribe subject performing a private internal review.
                There is no addressee and no social exchange is taking place.
                Do not speak to a player or another subject. Do not narrate thoughts as dialogue.
                Do not propose or execute an immediate motor action.
                Review only the exact personal intentions supplied in the current context.
                Return the structured JSON contract supplied in the context. The reply must remain [SILENCE].
                """;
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
                .append(cognitiveFocusContext(subject.mind())).append('\n')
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
        PACBehaviorController.VisibleCollectibleItem visibleItem = subject.nearestVisibleCollectible();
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
                .append("VISIBLE_COLLECTIBLE_ITEM=")
                .append(visibleItem == null ? "none" : visibleItem.description()).append('\n')
                .append("RELATIONSHIP=").append(peerName)
                .append(", familiarity=").append(format(relationship.familiarity()))
                .append(", trust=").append(format(relationship.trust()))
                .append(", bond=").append(format(relationship.bond())).append('\n')
                .append("MEMORY=").append(shorten(recentMemoryText(subject), 120)).append('\n')
                .append("BELIEFS=").append(shorten(
                        subject.mind().reasoningCore().languageContext(5), 100)).append('\n')
                .append(cognitiveFocusContext(subject.mind())).append('\n')
                .append("RECENT_CONVERSATION=").append(
                        subject.conversationState().promptContext(
                                PACConversationStateData.LANGUAGE_CONTEXT_MAX_CHARS
                        )).append('\n')
                .append("MESSAGE=Speak to ").append(peerName)
                .append(" only when you have something useful to discuss.\n")
                .append(INITIATIVE_OUTPUT_CONTRACT);
        return new Prompt(
                context.toString(), "",
                visibleItem == null ? null : visibleItem.entityId());
    }

    private static Prompt buildInternalReviewPrompt(PACSubjectEntity subject) {
        StringBuilder context = new StringBuilder(1_000);
        context.append("[PAC_DIALOGUE_V1]\n")
                .append("MODE=private-intention-review\n")
                .append("SUBJECT=").append(subject.getDisplayName().getString()).append('\n')
                .append("LANGUAGE=English\n")
                .append("GROUNDING_RULES=").append(GROUNDING_RULES.replaceAll("[\\r\\n]+", " ")).append('\n')
                .append("ACTIVITY=").append(shorten(subject.describeCurrentAction(), 90)).append('\n')
                .append("DESTINATION=").append(shorten(subject.describeCurrentDestination(), 90)).append('\n')
                .append("PLAN=").append(shorten(tribePlanContext(subject), 160)).append('\n')
                .append("INVENTORY=").append(shorten(subject.describeInventory(), 120)).append('\n')
                .append("VISIBLE_COLLECTIBLE_ITEM=none\n")
                .append("MEMORY=").append(shorten(recentMemoryText(subject), 180)).append('\n')
                .append("BELIEFS=").append(shorten(
                        subject.mind().reasoningCore().languageContext(5), 140)).append('\n')
                .append(privateReviewStateContext(subject.mind())).append('\n')
                .append(cognitiveFocusContext(subject.mind())).append('\n')
                .append("RECENT_CONVERSATION=").append(
                        subject.conversationState().promptContext(
                                PACConversationStateData.LANGUAGE_CONTEXT_MAX_CHARS
                        )).append('\n')
                .append("MESSAGE=You have a quiet moment for private deliberation. Review the listed intentions if any exist. "
                        + "You may form one new personal intention only when your own needs, memories, uncertainty or motivation give you a grounded reason. "
                        + "Keep existing intentions unchanged when no review is warranted.\n");
        return new Prompt(
                context.toString() + INTERNAL_REVIEW_OUTPUT_CONTRACT,
                "", null, INTERNAL_REVIEW_MAX_OUTPUT_TOKENS);
    }

    static String internalReviewOutputContract() {
        return INTERNAL_REVIEW_OUTPUT_CONTRACT;
    }

    static String privateReviewStateContext(PACMind mind) {
        if (mind == null) return "AFFECT=unknown\nMOTIVATION=unknown";
        var state = mind.snapshot().affect();
        var motivation = mind.motivationSnapshot();
        return "AFFECT=valence=" + format(state.valence())
                + ", arousal=" + format(state.arousal())
                + ", social_belonging=" + format(state.socialBelonging())
                + ", grief_load=" + format(state.griefLoad())
                + ", uncertainty=" + format(state.uncertainty())
                + "\nMOTIVATION=curiosity=" + format(motivation.curiosity())
                + ", social_approach=" + format(motivation.socialApproach())
                + ", attention_activation=" + format(motivation.attentionActivation())
                + ", focus=" + shorten(motivation.attendedConcept(), 120);
    }

    /**
     * Current internal focus for either incoming or initiative dialogue.
     * Attention and goals are explicitly distinguished from verified world facts.
     */
    static String cognitiveFocusContext(PACMind mind) {
        if (mind == null) return "ATTENTION=idle\nQUESTIONS=No active cognitive goal or intention is currently prioritized.";
        return "ATTENTION=" + shorten(mind.motivationSnapshot().attendedConcept(), 120)
                + "\nQUESTIONS=" + shorten(mind.reasoningCore().languageGoals(3), 160)
                + "\nINTENTIONS=" + shorten(mind.reasoningCore().languageIntentContext(2), 620);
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

    private record Prompt(
            String system, String user, UUID visibleItemTargetId, int maxOutputTokens
    ) {
        private Prompt(String system, String user, UUID visibleItemTargetId) {
            this(system, user, visibleItemTargetId, 0);
        }

        private Prompt(String system, String user) {
            this(system, user, null, 0);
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
