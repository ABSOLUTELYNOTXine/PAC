package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.communication.SpeechMessage;
import com.absolutelynotxine.pac.core.Experience;
import com.absolutelynotxine.pac.core.PACMind;
import com.absolutelynotxine.pac.core.PACReasoningCore;

import java.util.Map;
import java.util.UUID;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACLanguageRuntimeTest {
    @Test
    void removesInternalThinkingAndKeepsOnlyTheSpokenText() {
        assertEquals("I was looking for you.",
                PACLanguageRuntime.sanitizeGeneratedText(
                        "<think>Private draft.</think> I was looking for you."));
    }

    @Test
    void dropsAnUnclosedThinkingPrefix() {
        assertEquals("", PACLanguageRuntime.sanitizeGeneratedText(
                "<think>unfinished private text"));
    }

    @Test
    void normalizesMultilineOutputWithoutTruncatingStructuredPayloads() {
        assertEquals("Hello there. What are you building?",
                PACLanguageRuntime.sanitizeGeneratedText("Hello there.\n\nWhat are you building?"));
        assertEquals(700,
                PACLanguageRuntime.sanitizeGeneratedText("x".repeat(700)).length());
    }

    @Test
    void silenceIsAValidNonResponse() {
        assertEquals("[SILENCE]", PACLanguageRuntime.sanitizeGeneratedText("[SILENCE]"));
        assertEquals("[SILENCE]",
                PACLanguageRuntime.sanitizeGeneratedText("[SILENCE] because nothing is relevant"));
        assertEquals("", PACLanguageRuntime.sanitizeGeneratedText("   "));
    }

    @Test
    void privateReviewStateContextIncludesAffectAndMotivationSignals() {
        PACMind mind = new PACMind(UUID.randomUUID());
        mind.experience(new Experience(
                1L,
                Experience.Kind.REFLECTION,
                "unimplemented_intent_proposal:check the river crossing",
                UUID.randomUUID(),
                Map.of(
                        "personal_relevance", 0.75D,
                        "novelty", 0.45D,
                        "proposal_only", 1.0D,
                        "executed", 0.0D
                )
        ));
        mind.advance(0.05D, 10L);

        String context = PACLanguageRuntime.privateReviewStateContext(mind);

        assertTrue(context.startsWith("AFFECT=valence="));
        assertTrue(context.contains(", social_belonging="));
        assertTrue(context.contains(", grief_load="));
        assertTrue(context.contains(", uncertainty="));
        assertTrue(context.contains("\nMOTIVATION=curiosity="));
        assertTrue(context.contains(", social_approach="));
        assertTrue(context.contains(", attention_activation="));
        assertTrue(context.contains("focus=cognitive_goal:"));
    }

    @Test
    void privateReviewSanitizerRemovesUnexpectedSpeechActionsAndSocialReports() {
        PACLanguageRuntime.LanguageTurn generated = PACLanguageRuntime.parseLanguageTurn(
                """
                {"action":"FOLLOW_SPEAKER","intent_decision":"REVISE",
                 "reviewed_intent":"move closer to the river",
                 "revised_intent":"watch the river from higher ground",
                 "report_person":"Flint","report_sentiment":"negative",
                 "reply":"Come with me. The river is dangerous."}
                """
        );

        PACLanguageRuntime.LanguageTurn privateTurn =
                PACLanguageRuntime.sanitizeInternalReviewTurn(generated);

        assertEquals(PACLanguageRuntime.ActionIntent.NONE, privateTurn.action());
        assertFalse(privateTurn.hasAction());
        assertFalse(privateTurn.shouldSpeak());
        assertEquals("[SILENCE]", privateTurn.reply());
        assertEquals("", privateTurn.reportPerson());
        assertFalse(privateTurn.negativeSocialReport());
        assertEquals(PACReasoningCore.IntentionReviewDecision.REVISE,
                privateTurn.intentionReview().decision());
        assertEquals("watch the river from higher ground",
                privateTurn.intentionReview().revisedIntent());
    }

    @Test
    void privateIntentionReviewContractCannotSpeakOrIssueAnImmediateAction() {
        String contract = PACLanguageRuntime.internalReviewOutputContract();

        assertTrue(contract.startsWith("TASK=reply-json"));
        assertTrue(contract.contains("action must be exactly NONE"));
        assertTrue(contract.contains("reply must be exactly [SILENCE]"));
        assertTrue(contract.contains("This is private internal deliberation"));
        assertTrue(contract.contains("reviewed_intent must exactly match one entry in INTENTIONS"));
        assertTrue(contract.contains("Never add Markdown, explanations, extra fields"));
    }

    @Test
    void parsesPrivateReviewDecisionWithoutCreatingSpeechOrMotorIntent() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                """
                {"action":"NONE","intent_decision":"REVISE",
                 "reviewed_intent":"move closer to the river",
                 "revised_intent":"watch the river from higher ground",
                 "report_person":"","report_sentiment":"neutral","reply":"[SILENCE]"}
                """
        );

        assertEquals(PACLanguageRuntime.ActionIntent.NONE, turn.action());
        assertFalse(turn.hasAction());
        assertFalse(turn.shouldSpeak());
        assertEquals("watch the river from higher ground",
                turn.intentionReview().revisedIntent());
        assertTrue(turn.hasIntentionReview());
    }

    @Test
    void conversationLanguageIsConfigurableWithoutChangingGameUiLanguage() {
        assertEquals("English", PACLanguageRuntime.normalizeLanguage("en"));
        assertEquals("English", PACLanguageRuntime.normalizeLanguage(" ENGLISH "));
        assertThrows(IllegalArgumentException.class,
                () -> PACLanguageRuntime.normalizeLanguage("ru"));
        assertThrows(IllegalArgumentException.class,
                () -> PACLanguageRuntime.normalizeLanguage("Russian"));
        assertThrows(IllegalArgumentException.class,
                () -> PACLanguageRuntime.normalizeLanguage("French"));
    }

    @Test
    void proactiveDialogueHasAnExplicitTrainingAlignedOutputContract() {
        String contract = PACLanguageRuntime.initiativeOutputContract();

        assertTrue(contract.startsWith("TASK=reply-json"));
        assertTrue(contract.contains("these seven string fields in this order: action, intent_decision, reviewed_intent, revised_intent"));
        assertTrue(contract.contains("intent_decision must be NONE, ADOPT, ABANDON or REVISE"));
        assertTrue(contract.contains("ADOPT makes the selected proposal a continuing personal goal"));
        assertTrue(contract.contains("short, free-form description of an intention"));
        assertTrue(contract.contains("known Minecraft actions are not an exhaustive vocabulary"));
        assertTrue(contract.contains("Use exactly [SILENCE] when you deliberately choose not to speak"));
        assertTrue(contract.contains("personal memory, recent conversation, current activity, or current perception"));
        assertTrue(contract.contains("one plain JSON string"));
        assertTrue(contract.contains("grounded warning about a named person"));
        assertTrue(contract.contains("Do not add Markdown"));
        assertFalse(contract.contains("\"reply\":\"one or two short natural spoken sentences"));
    }

    @Test
    void incomingDialogueContractSupportsOpenIntentionsAndDeliberateSilence() {
        String contract = PACLanguageRuntime.turnOutputContract();

        assertTrue(contract.startsWith("TASK=reply-json"));
        assertTrue(contract.contains("these seven string fields in this order: action, intent_decision, reviewed_intent, revised_intent"));
        assertTrue(contract.contains("reviewed_intent must exactly match one entry in INTENTIONS"));
        assertTrue(contract.contains("FOLLOW_SPEAKER means leave this spot and accompany the speaker"));
        assertTrue(contract.contains("STOP means remain at the current position and stop moving"));
        assertTrue(contract.contains("COLLECT_VISIBLE_ITEM means pick up an item"));
        assertTrue(contract.contains("short free-form description of your immediate intention"));
        assertTrue(contract.contains("not a closed enumeration"));
        assertTrue(contract.contains("exactly [SILENCE] when you deliberately choose not to speak"));
        assertTrue(contract.contains("Any other intention description is preserved for later interpretation"));
        assertTrue(contract.contains("Never put an object, array, action label, or second JSON structure inside reply."));
        assertTrue(contract.contains("Use NONE when you have no immediate action"));
        assertFalse(contract.contains("\"reply\":\"one or two short natural spoken sentences"));
        assertTrue(contract.contains("grounded warning about a named person"));
    }

    @Test
    void groundingRulesDoNotTreatPlansOrTheCampSettingAsProofOfNearbyObjects() {
        String rules = PACLanguageRuntime.groundingRules();

        assertTrue(rules.contains("PLAN describes intentions, not proof"));
        assertTrue(rules.contains("VISIBLE_COLLECTIBLE_ITEM=none means no pickup target"));
        assertTrue(rules.contains("A player's or peer's statement is a report"));
        assertTrue(rules.contains("unimplemented_intent_proposal"));
        assertTrue(rules.contains("not proof that an action was attempted"));
        assertTrue(rules.contains("ATTENTION is your current internal focus"));
        assertTrue(rules.contains("QUESTIONS lists unresolved cognitive goals and intentions"));
        assertTrue(rules.contains("Never invent a campfire"));
        assertTrue(rules.contains("ask where it is"));
    }

    @Test
    void structuredModelOutputPreservesTheActualReplyAndRecognizedAction() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"reply\":\"I can come with you.\",\"action\":\"FOLLOW_SPEAKER\","
                        + "\"report_person\":\"\",\"report_sentiment\":\"neutral\"}");
        assertEquals("I can come with you.", turn.reply());
        assertEquals(PACLanguageRuntime.ActionIntent.FOLLOW_SPEAKER, turn.action());
    }

    @Test
    void deliberateSilenceCanRetainAnUnmappedIntent() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"action\":\"retreat\",\"report_person\":\"\","
                        + "\"report_sentiment\":\"neutral\",\"reply\":\"[SILENCE]\"}");

        assertFalse(turn.shouldSpeak());
        assertEquals(PACLanguageRuntime.ActionIntent.NONE, turn.action());
        assertEquals("retreat", turn.unmappedIntent());
        assertTrue(turn.hasUnmappedIntent());
    }

    @Test
    void lowercaseUnknownIntentIsNormalizedAndPreserved() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"action\":\"kill\",\"report_person\":\"\","
                        + "\"report_sentiment\":\"neutral\",\"reply\":\"I won't go near them.\"}");

        assertEquals("kill", turn.unmappedIntent());
        assertFalse(turn.hasAction());
    }

    @Test
    void placeholderRepliesAreSuppressedWithoutDroppingTheirAction() {
        for (String placeholder : new String[]{"undefined", "null", "n/a", "TBD", "placeholder"}) {
            PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                    "{\"action\":\"STOP\",\"report_person\":\"\","
                            + "\"report_sentiment\":\"neutral\",\"reply\":\""
                            + placeholder + "\"}");

            assertFalse(turn.shouldSpeak(), placeholder);
            assertTrue(turn.hasAction(), placeholder);
            assertEquals(PACLanguageRuntime.ActionIntent.STOP, turn.action(), placeholder);
        }
    }

    @Test
    void truncatedStructuredOutputKeepsTheActionGeneratedBeforeTheReply() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"action\":\"FOLLOW_SPEAKER\",\"report_person\":\"\","
                        + "\"report_sentiment\":\"neutral\",\"reply\":\"I'm coming.\"");

        assertEquals("I'm coming.", turn.reply());
        assertEquals(PACLanguageRuntime.ActionIntent.FOLLOW_SPEAKER, turn.action());
    }

    @Test
    void truncatedOutputWithoutACompleteReplyStillKeepsItsBoundedAction() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"action\":\"STOP\",\"report_person\":\"\","
                        + "\"report_sentiment\":\"neutral\",\"reply\":\"");

        assertEquals("[SILENCE]", turn.reply());
        assertEquals(PACLanguageRuntime.ActionIntent.STOP, turn.action());
    }

    @Test
    void outputContractDescribesTheActionBeforeFreeFormReplyWithoutAnExamplePayload() {
        String prompt = PACLanguageRuntime.initiativeOutputContract();

        assertTrue(prompt.startsWith("TASK=reply-json"));
        assertTrue(prompt.contains("short, free-form description of an intention"));
        assertTrue(prompt.contains("The reply field must be one plain JSON string"));
        assertFalse(prompt.contains("\"reply\":\"one or two short natural spoken sentences"));
    }

    @Test
    void silenceSuppressesSpeechWithoutSuppressingTheAction() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"action\":\"STOP\",\"report_person\":\"\","
                        + "\"report_sentiment\":\"neutral\",\"reply\":\"[SILENCE]\"}"
        );

        assertFalse(turn.shouldSpeak());
        assertTrue(turn.hasAction());
        assertEquals(PACLanguageRuntime.ActionIntent.STOP, turn.action());
    }

    @Test
    void structuredPayloadLongerThanSpeechLimitRetainsActionAndSocialReport() {
        String reply = "x".repeat(440);
        String person = "R".repeat(64);
        String payload = "{\"reply\":\"" + reply
                + "\",\"action\":\"FOLLOW_SPEAKER\",\"report_person\":\""
                + person + "\",\"report_sentiment\":\"negative\"}";
        assertTrue(payload.length() > SpeechMessage.MAX_CONTENT_LENGTH);

        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(payload);

        assertEquals(reply, turn.reply());
        assertEquals(PACLanguageRuntime.ActionIntent.FOLLOW_SPEAKER, turn.action());
        assertEquals(person, turn.reportPerson());
        assertTrue(turn.negativeSocialReport());
    }

    @Test
    void plainTextRepliesAreBoundedAfterParsing() {
        PACLanguageRuntime.LanguageTurn turn =
                PACLanguageRuntime.parseLanguageTurn("x".repeat(700));

        assertEquals(SpeechMessage.MAX_CONTENT_LENGTH, turn.reply().length());
    }

    @Test
    void unknownIntentIsPreservedWithoutBecomingAnExecutableGameCommand() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"reply\":\"I will make a shelter.\",\"action\":\"BUILD_SHELTER\"}");
        assertEquals("I will make a shelter.", turn.reply());
        assertEquals(PACLanguageRuntime.ActionIntent.NONE, turn.action());
        assertEquals("BUILD_SHELTER", turn.unmappedIntent());
        assertTrue(turn.hasUnmappedIntent());
        assertFalse(turn.hasAction());
    }

    @Test
    void dialogueCognitiveContextKeepsTheWholeLongReviewTarget() {
        PACMind mind = new PACMind(UUID.randomUUID());
        String longIntent = "consider " + "a".repeat(210);
        mind.experience(new Experience(
                1L,
                Experience.Kind.REFLECTION,
                "unimplemented_intent_proposal:" + longIntent,
                UUID.randomUUID(),
                Map.of("personal_relevance", 0.75D, "proposal_only", 1.0D, "executed", 0.0D)
        ));
        mind.advance(0.05D, 10L);

        String context = PACLanguageRuntime.cognitiveFocusContext(mind);

        assertTrue(context.contains("INTENTIONS=- status=CONSIDERED; intention=" + longIntent));
        assertTrue(context.length() < 700);
    }

    @Test
    void dialogueCognitiveContextIncludesCurrentAttentionAndOpenGoals() {
        PACMind mind = new PACMind(UUID.randomUUID());
        mind.experience(new Experience(
                1L,
                Experience.Kind.REFLECTION,
                "unimplemented_intent_proposal:ask Flint about the cave",
                UUID.randomUUID(),
                Map.of("personal_relevance", 0.75D, "proposal_only", 1.0D, "executed", 0.0D)
        ));
        mind.advance(0.05D, 10L);

        String context = PACLanguageRuntime.cognitiveFocusContext(mind);

        assertTrue(context.startsWith(
                "ATTENTION=cognitive_goal:consider_proposed_intention:ask Flint about the cave"));
        assertTrue(context.contains("\nQUESTIONS="));
        assertTrue(context.contains("\nINTENTIONS=- status=CONSIDERED; intention=ask Flint about the cave"));
        assertTrue(context.contains("consider_proposed_intention: ask Flint about the cave"));
    }
}
