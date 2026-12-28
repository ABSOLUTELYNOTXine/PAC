package com.absolutelynotxine.pac.minecraft;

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
    void normalizesMultilineOutputAndBoundsChatMessages() {
        assertEquals("Hello there. What are you building?",
                PACLanguageRuntime.sanitizeGeneratedText("Hello there.\n\nWhat are you building?"));
        assertEquals(512,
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
    void structuredModelOutputPreservesTheActualReplyAndBoundedAction() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"reply\":\"I can come with you.\",\"action\":\"FOLLOW_SPEAKER\","
                        + "\"report_person\":\"\",\"report_sentiment\":\"neutral\"}");
        assertEquals("I can come with you.", turn.reply());
        assertEquals(PACLanguageRuntime.ActionIntent.FOLLOW_SPEAKER, turn.action());
    }

    @Test
    void invalidStructuredActionsDoNotBecomeGameCommands() {
        PACLanguageRuntime.LanguageTurn turn = PACLanguageRuntime.parseLanguageTurn(
                "{\"reply\":\"I will wait here.\",\"action\":\"teleport\"}");
        assertEquals("I will wait here.", turn.reply());
        assertEquals(PACLanguageRuntime.ActionIntent.NONE, turn.action());
    }
}
