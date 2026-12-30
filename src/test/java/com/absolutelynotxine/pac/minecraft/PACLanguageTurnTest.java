package com.absolutelynotxine.pac.minecraft;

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
}
