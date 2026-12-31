package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.core.PACReasoningCore;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PACLanguageTurnTest {
    @Test
    void separatesNaturalReplyFromFollowInstruction() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"reply\":\"I can come with you.\",\"action\":\"FOLLOW_SPEAKER\"}");

        assertEquals("I can come with you.", turn.reply());
        assertEquals(PACLanguageRuntime.ActionIntent.FOLLOW_SPEAKER, turn.action());
    }

    @Test
    void retainsUnknownIntentAsAProposalInsteadOfExecutingIt() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"reply\":\"I will make a shelter.\",\"action\":\"BUILD_SHELTER\"}");

        assertEquals("I will make a shelter.", turn.reply());
        assertEquals(PACLanguageRuntime.ActionIntent.NONE, turn.action());
        assertEquals("BUILD_SHELTER", turn.unmappedIntent());
        assertTrue(turn.hasUnmappedIntent());
        assertFalse(turn.hasAction());
    }

    @Test
    void lowercaseIntentLabelsAreNormalizedButNotExecuted() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"reply\":\"I will back away.\",\"action\":\"retreat\"}");

        assertEquals(PACLanguageRuntime.ActionIntent.NONE, turn.action());
        assertEquals("retreat", turn.unmappedIntent());
        assertTrue(turn.hasUnmappedIntent());
    }

    @Test
    void keepsNaturalLanguageIntentionDescriptionsVerbatim() {
        String intention = "move closer and warn Flint about the cave";
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"reply\":\"I should tell Flint.\",\"action\":\""
                        + intention + "\"}");

        assertEquals(PACLanguageRuntime.ActionIntent.NONE, turn.action());
        assertEquals(intention, turn.unmappedIntent());
        assertTrue(turn.hasUnmappedIntent());
    }

    @Test
    void parsesDeliberateNegativeSocialReportOnlyWhenTheModelNamesAPerson() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"reply\":\"Morplin hit me earlier. I do not trust him.\","
                        + "\"action\":\"NONE\","
                        + "\"report_person\":\"Morplin\","
                        + "\"report_sentiment\":\"negative\"}");

        assertEquals("Morplin", turn.reportPerson());
        assertTrue(turn.negativeSocialReport());
    }

    @Test
    void ordinaryDialogueDoesNotGenerateASocialReport() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"reply\":\"The river is close.\",\"action\":\"NONE\","
                        + "\"report_person\":\"\",\"report_sentiment\":\"neutral\"}");

        assertEquals("", turn.reportPerson());
        assertFalse(turn.negativeSocialReport());
    }

    @Test
    void recoversSpokenReplyWhenTokenBudgetCutsOffTheFinalJsonBrace() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"reply\":\"I don't want to fight. Let's talk instead.\",\"action\":\"NONE\"");

        assertEquals("I don't want to fight. Let's talk instead.", turn.reply());
        assertEquals(PACLanguageRuntime.ActionIntent.NONE, turn.action());
    }

    @Test
    void malformedStructuredOutputNeverLeaksRawJsonIntoSpeech() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"reply\":\"unfinished\\q\",\"action\":}");

        assertEquals("[SILENCE]", turn.reply());
        assertEquals(PACLanguageRuntime.ActionIntent.NONE, turn.action());
    }

    @Test
    void keepsPlainConversationalOutputWhenModelDoesNotReturnJson() {
        PACLanguageRuntime.LanguageTurn turn =
                PACLanguageRuntime.parseLanguageTurn("I am looking around the area.");

        assertEquals("I am looking around the area.", turn.reply());
        assertEquals(PACLanguageRuntime.ActionIntent.NONE, turn.action());
    }

    @Test
    void parsesVisibleItemCollectionAsAProposalRatherThanAnUnverifiedPickup() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"reply\":\"I will pick up the item I can see.\",\"action\":\"COLLECT_VISIBLE_ITEM\"}");

        assertEquals("I will pick up the item I can see.", turn.reply());
        assertEquals(PACLanguageRuntime.ActionIntent.COLLECT_VISIBLE_ITEM, turn.action());
        assertNull(turn.visibleItemTargetId());
    }

    @Test
    void collectionIntentKeepsTheExactEntityCapturedByItsPrompt() {
        java.util.UUID observedItemId = java.util.UUID.randomUUID();
        PACLanguageRuntime.LanguageTurn parsed = PACLanguageRuntime.parseLanguageTurn(
                """
                {"reply":"I will pick up the item I can see.","action":"COLLECT_VISIBLE_ITEM"}
                """
        );

        PACLanguageRuntime.LanguageTurn bound = parsed.withVisibleItemTarget(observedItemId);

        assertEquals(observedItemId, bound.visibleItemTargetId());
        assertEquals(PACLanguageRuntime.ActionIntent.COLLECT_VISIBLE_ITEM, bound.action());
        assertEquals(parsed.reply(), bound.reply());
    }

    @Test
    void languageOutputCannotInventAnEntityTargetForCollection() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                """
                {"reply":"Collect that item.","action":"COLLECT_VISIBLE_ITEM"}
                """
        );

        assertNull(turn.visibleItemTargetId());
    }

    @Test
    void parsesPrivateProposalDecisionWithAnEmptyReviewedTarget() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                """
                {"action":"NONE","intent_decision":"PROPOSE","reviewed_intent":"",
                 "revised_intent":"check the slope for oak logs","report_person":"",
                 "report_sentiment":"neutral","reply":"[SILENCE]"}
                """
        );

        assertEquals(PACLanguageRuntime.ActionIntent.NONE, turn.action());
        assertFalse(turn.hasAction());
        assertFalse(turn.shouldSpeak());
        assertTrue(turn.hasIntentionReview());
        assertEquals(PACReasoningCore.IntentionReviewDecision.PROPOSE,
                turn.intentionReview().decision());
        assertEquals("", turn.intentionReview().reviewedIntent());
        assertEquals("check the slope for oak logs", turn.intentionReview().revisedIntent());
    }

    @Test
    void parsesAnExplicitAdoptionDecisionWithoutTurningItIntoAnImmediateAction() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                """
                {"action":"NONE","intent_decision":"ADOPT","reviewed_intent":"warn Flint about the cave",
                 "revised_intent":"","report_person":"","report_sentiment":"neutral",
                 "reply":"I'll keep that as something I want to do."}
                """
        );

        assertEquals(PACLanguageRuntime.ActionIntent.NONE, turn.action());
        assertEquals(PACReasoningCore.IntentionReviewDecision.ADOPT,
                turn.intentionReview().decision());
        assertEquals("warn Flint about the cave", turn.intentionReview().reviewedIntent());
        assertEquals("", turn.intentionReview().revisedIntent());
        assertTrue(turn.hasIntentionReview());
    }

    @Test
    void parsesAbandonAndRevisionDecisionsAsSeparatePersistentGoalOperations() {
        PACLanguageRuntime.LanguageTurn abandon = PACLanguageRuntime.parseLanguageTurn(
                """
                {"action":"NONE","intent_decision":"ABANDON","reviewed_intent":"approach the cave entrance",
                 "revised_intent":"","report_person":"","report_sentiment":"neutral",
                 "reply":"I don't need to approach it now."}
                """
        );
        PACLanguageRuntime.LanguageTurn revise = PACLanguageRuntime.parseLanguageTurn(
                """
                {"action":"NONE","intent_decision":"REVISE","reviewed_intent":"move closer to the river",
                 "revised_intent":"watch the river from higher ground","report_person":"",
                 "report_sentiment":"neutral","reply":"I'll watch from higher ground instead."}
                """
        );

        assertEquals(PACReasoningCore.IntentionReviewDecision.ABANDON,
                abandon.intentionReview().decision());
        assertEquals("approach the cave entrance", abandon.intentionReview().reviewedIntent());
        assertEquals(PACReasoningCore.IntentionReviewDecision.REVISE,
                revise.intentionReview().decision());
        assertEquals("watch the river from higher ground", revise.intentionReview().revisedIntent());
    }

    @Test
    void malformedReviewCombinationsAreIgnoredWithoutDroppingTheSpeechTurn() {
        PACLanguageRuntime.LanguageTurn adoptWithoutTarget = PACLanguageRuntime.parseLanguageTurn(
                """
                {"action":"NONE","intent_decision":"ADOPT","reviewed_intent":"",
                 "revised_intent":"","report_person":"","report_sentiment":"neutral","reply":"I will wait."}
                """
        );
        PACLanguageRuntime.LanguageTurn sameTextRevision = PACLanguageRuntime.parseLanguageTurn(
                """
                {"action":"NONE","intent_decision":"REVISE","reviewed_intent":"stay here",
                 "revised_intent":"stay here","report_person":"","report_sentiment":"neutral",
                 "reply":"I'll stay here."}
                """
        );
        PACLanguageRuntime.LanguageTurn invalidDecision = PACLanguageRuntime.parseLanguageTurn(
                """
                {"action":"NONE","intent_decision":"DELETE","reviewed_intent":"stay here",
                 "revised_intent":"","report_person":"","report_sentiment":"neutral","reply":"No."}
                """
        );

        for (PACLanguageRuntime.LanguageTurn turn :
                new PACLanguageRuntime.LanguageTurn[]{adoptWithoutTarget, sameTextRevision, invalidDecision}) {
            assertEquals(PACReasoningCore.IntentionReviewDecision.NONE,
                    turn.intentionReview().decision());
            assertFalse(turn.hasIntentionReview());
            assertTrue(turn.shouldSpeak());
        }
    }

    @Test
    void recoversCompleteReviewFieldsFromAJsonTurnCutOffBeforeItsClosingBrace() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"action\":\"NONE\",\"intent_decision\":\"REVISE\","
                        + "\"reviewed_intent\":\"move closer to the river\","
                        + "\"revised_intent\":\"watch the river from higher ground\","
                        + "\"report_person\":\"\",\"report_sentiment\":\"neutral\","
                        + "\"reply\":\"I'll watch from higher ground.\""
        );

        assertEquals("I'll watch from higher ground.", turn.reply());
        assertEquals(PACReasoningCore.IntentionReviewDecision.REVISE,
                turn.intentionReview().decision());
        assertEquals("move closer to the river", turn.intentionReview().reviewedIntent());
        assertEquals("watch the river from higher ground", turn.intentionReview().revisedIntent());
    }

    @Test
    void visibleTargetCopyPreservesStructuredIntentionReview() {
        java.util.UUID itemId = java.util.UUID.randomUUID();
        PACLanguageRuntime.LanguageTurn parsed = PACLanguageRuntime.parseLanguageTurn(
                """
                {"action":"COLLECT_VISIBLE_ITEM","intent_decision":"ADOPT",
                 "reviewed_intent":"warn Flint about the cave","revised_intent":"",
                 "report_person":"","report_sentiment":"neutral","reply":"I'll remember that."}
                """
        );

        PACLanguageRuntime.LanguageTurn bound = parsed.withVisibleItemTarget(itemId);

        assertEquals(itemId, bound.visibleItemTargetId());
        assertEquals(PACReasoningCore.IntentionReviewDecision.ADOPT,
                bound.intentionReview().decision());
        assertEquals("warn Flint about the cave", bound.intentionReview().reviewedIntent());
    }
}
