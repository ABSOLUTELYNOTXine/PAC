package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACLanguageRuntimeTest {
    @Test
    void removesInternalThinkingAndKeepsTheFinalUtterance() {
        assertEquals("I was looking for you.",
                PACLanguageRuntime.sanitizeGeneratedText(
                        "<think>Let me consider the context.</think> I was looking for you."));
    }

    @Test
    void dropsAnUnclosedThinkingPrefix() {
        assertEquals("", PACLanguageRuntime.sanitizeGeneratedText(
                "<think>unfinished internal text without a final answer"));
    }

    @Test
    void normalizesMultilineOutputAndBoundsChatMessages() {
        assertEquals("Hello there. What are you building?",
                PACLanguageRuntime.sanitizeGeneratedText(
                        "Hello there.\n\nWhat are you building?"));
        assertEquals(512,
                PACLanguageRuntime.sanitizeGeneratedText("x".repeat(700)).length());
    }

    @Test
    void silenceIsAValidNonResponse() {
        assertEquals("[SILENCE]", PACLanguageRuntime.sanitizeGeneratedText("[SILENCE]"));
        assertEquals("[SILENCE]", PACLanguageRuntime.sanitizeGeneratedText("[SILENCE] because nothing is relevant"));
        assertEquals("", PACLanguageRuntime.sanitizeGeneratedText("   "));
    }

    @Test
    void conversationLanguageIsConfigurableWithoutChangingGameUiLanguage() {
        assertEquals("English", PACLanguageRuntime.normalizeLanguage("en"));
        assertEquals("English", PACLanguageRuntime.normalizeLanguage(" ENGLISH "));
        assertEquals("Russian", PACLanguageRuntime.normalizeLanguage("ru"));
        assertEquals("Russian", PACLanguageRuntime.normalizeLanguage("Russian"));
        assertThrows(IllegalArgumentException.class,
                () -> PACLanguageRuntime.normalizeLanguage("French"));
    }

    @Test
    void onlyLoopbackHttpEndpointsAreAllowed() {
        assertTrue(PACLanguageRuntime.isLoopbackEndpoint(
                "http://127.0.0.1:8080/v1/chat/completions"));
        assertTrue(PACLanguageRuntime.isLoopbackEndpoint(
                "http://localhost:8080/v1/chat/completions"));
        assertFalse(PACLanguageRuntime.isLoopbackEndpoint(
                "https://example.com/v1/chat/completions"));
        assertFalse(PACLanguageRuntime.isLoopbackEndpoint(
                "http://0.0.0.0:8080/v1/chat/completions"));
        assertFalse(PACLanguageRuntime.isLoopbackEndpoint("file:///tmp/model"));
    }
}
