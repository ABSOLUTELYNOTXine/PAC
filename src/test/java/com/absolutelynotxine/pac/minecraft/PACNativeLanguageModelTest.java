package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class PACNativeLanguageModelTest {
    @Test
    void promptTokenizerUsesOwnUtf8ByteVocabularyAndRetainsBos() {
        long[] tokens = PACNativeLanguageModel.encodePrompt("Ash: Привет");
        assertEquals(PACNativeLanguageModel.BOS_TOKEN, tokens[0]);
        assertEquals("Ash: Привет",
                new String(toBytes(tokens), StandardCharsets.UTF_8));
        for (int index = 1; index < tokens.length; index++) {
            assertTrue(tokens[index] >= 0 && tokens[index] <= 255);
        }
    }

    @Test
    void longPromptsAreBoundedWithoutCuttingTheNewestMessage() {
        String prompt = "old-context-".repeat(200) + "LATEST_MESSAGE=stay here";
        long[] tokens = PACNativeLanguageModel.encodePrompt(prompt);
        assertEquals(1025, tokens.length);
        assertEquals("LATEST_MESSAGE=stay here",
                new String(toBytes(tokens), StandardCharsets.UTF_8).substring(
                        "old-context-".repeat(200).length() - (1024 - "LATEST_MESSAGE=stay here".length())));
    }

    @Test
    void outputDecoderRejectsInvalidBoundsAndHandlesUtf8() {
        byte[] bytes = "Доброе утро".getBytes(StandardCharsets.UTF_8);
        assertEquals("Доброе утро", PACNativeLanguageModel.decodeGenerated(bytes, bytes.length));
        assertThrows(IllegalArgumentException.class,
                () -> PACNativeLanguageModel.decodeGenerated(bytes, bytes.length + 1));
        assertThrows(IllegalArgumentException.class,
                () -> PACNativeLanguageModel.decodeGenerated(bytes, -1));
    }

    @Test
    void tokenSamplerNeverSelectsPaddingOrBosTokens() {
        float[] logits = new float[PACNativeLanguageModel.VOCAB_SIZE];
        logits[PACNativeLanguageModel.PAD_TOKEN] = 1000.0F;
        logits[PACNativeLanguageModel.BOS_TOKEN] = 900.0F;
        logits['A'] = 10.0F;
        logits[PACNativeLanguageModel.EOS_TOKEN] = 9.0F;

        for (int index = 0; index < 100; index++) {
            int selected = PACNativeLanguageModel.sampleToken(logits, new HashMap<>());
            assertNotEquals(PACNativeLanguageModel.PAD_TOKEN, selected);
            assertNotEquals(PACNativeLanguageModel.BOS_TOKEN, selected);
        }
    }

    @Test
    void repetitionPenaltyCanReduceTheScoreOfRepeatedBytes() {
        float[] logits = new float[PACNativeLanguageModel.VOCAB_SIZE];
        logits['A'] = 10.0F;
        logits['B'] = 50.0F;
        Map<Integer, Integer> repeats = new HashMap<>();
        repeats.put((int) 'A', 3);
        int selected = PACNativeLanguageModel.sampleToken(logits, repeats);
        assertEquals((int) 'B', selected);
    }

    private static byte[] toBytes(long[] tokenIds) {
        byte[] bytes = new byte[tokenIds.length - 1];
        for (int index = 1; index < tokenIds.length; index++) {
            bytes[index - 1] = (byte) tokenIds[index];
        }
        return bytes;
    }
}
