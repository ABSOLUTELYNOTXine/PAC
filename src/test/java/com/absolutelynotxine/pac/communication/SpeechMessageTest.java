package com.absolutelynotxine.pac.communication;

import org.junit.jupiter.api.Test;
import java.util.UUID;
import static org.junit.jupiter.api.Assertions.*;

class SpeechMessageTest {
    @Test
    void messageSurvivesNbtRoundTripWithSpeakerAndRecipient() {
        UUID speaker = UUID.randomUUID();
        UUID recipient = UUID.randomUUID();
        SpeechMessage original = SpeechMessage.create(
                speaker, "Pax", recipient, SpeechAct.WARNING,
                "There is something moving near the trees.", 1234L
        );
        SpeechMessage restored = SpeechMessage.load(original.save());

        assertEquals(original.messageId(), restored.messageId());
        assertEquals(speaker, restored.speakerId());
        assertEquals(recipient, restored.recipientId());
        assertEquals(SpeechAct.WARNING, restored.act());
        assertEquals(original.content(), restored.content());
        assertEquals(1234L, restored.createdAt());
        assertTrue(restored.isAddressedTo(recipient));
        assertFalse(restored.isAddressedTo(UUID.randomUUID()));
    }

    @Test
    void messageRejectsEmptyAndOversizedContent() {
        UUID speaker = UUID.randomUUID();
        assertThrows(IllegalArgumentException.class, () ->
                SpeechMessage.create(speaker, "Pax", null, SpeechAct.STATEMENT, "  ", 0L));
        assertThrows(IllegalArgumentException.class, () ->
                SpeechMessage.create(speaker, "Pax", null, SpeechAct.STATEMENT,
                        "x".repeat(SpeechMessage.MAX_CONTENT_LENGTH + 1), 0L));
    }

    @Test
    void broadcastMessageIsAddressedToEveryListener() {
        SpeechMessage message = SpeechMessage.create(
                UUID.randomUUID(), "Pax", null, SpeechAct.STATEMENT, "Come here.", 5L
        );
        assertTrue(message.isAddressedTo(UUID.randomUUID()));
    }
}
