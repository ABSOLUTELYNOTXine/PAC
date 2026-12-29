package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import java.nio.charset.StandardCharsets;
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
        String newest = "LATEST_MESSAGE=stay here";
        String prompt = "old-context-".repeat(200) + newest;
        long[] tokens = PACNativeLanguageModel.encodePrompt(prompt);
        assertEquals(1537, tokens.length);
        assertTrue(new String(toBytes(tokens), StandardCharsets.UTF_8).endsWith(newest));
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
            int selected = PACNativeLanguageModel.sampleToken(logits, new byte[0], 0);
            assertNotEquals(PACNativeLanguageModel.PAD_TOKEN, selected);
            assertNotEquals(PACNativeLanguageModel.BOS_TOKEN, selected);
        }
    }

    @Test
    void repeatedByteNgramsArePenalizedWithoutPenalizingCommonLetterFrequency() {
        byte[] history = "abcXdefabc".getBytes(StandardCharsets.UTF_8);

        double repeatedContinuation = PACNativeLanguageModel.repetitionAdjustedScore(
                'X', 10.0D, history, history.length);
        double ordinaryContinuation = PACNativeLanguageModel.repetitionAdjustedScore(
                'Y', 9.7D, history, history.length);

        assertEquals(10.0D - 0.72D, repeatedContinuation, 1.0e-9D);
        assertEquals(9.7D, ordinaryContinuation, 1.0e-9D);
    }

    @Test
    void repeatedIndividualLettersAreNotPenalizedInIsolation() {
        byte[] history = "eeeeeeeeeeeeabc".getBytes(StandardCharsets.UTF_8);

        assertEquals(10.0D, PACNativeLanguageModel.repetitionAdjustedScore(
                'e', 10.0D, history, history.length), 1.0e-9D);
    }


    private static byte[] toBytes(long[] tokenIds) {
        byte[] bytes = new byte[tokenIds.length - 1];
        for (int index = 1; index < tokenIds.length; index++) {
            bytes[index - 1] = (byte) tokenIds[index];
        }
        return bytes;
    }
}
