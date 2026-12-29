package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.communication.SpeechAct;
import com.absolutelynotxine.pac.communication.SpeechMessage;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACConversationStateDataTest {
    @Test
    void eachSubjectOwnsAnIndependentRecentDialogueWindow() {
        PACConversationStateData ash = new PACConversationStateData();
        PACConversationStateData flint = new PACConversationStateData();

        ash.record("Player", "Have you found water?");
        ash.record("Ash", "I saw a stream east of camp.");
        flint.record("Flint", "I am looking for dry ground.");

        assertTrue(ash.promptContext().contains("Have you found water?"));
        assertFalse(ash.promptContext().contains("I am looking for dry ground."));
        assertTrue(flint.promptContext().contains("I am looking for dry ground."));
        assertFalse(flint.promptContext().contains("Have you found water?"));
    }

    @Test
    void retryPromptContextExcludesTheCurrentMessageButKeepsEarlierTurns() {
        java.util.UUID messageId = java.util.UUID.randomUUID();
        SpeechMessage current = new SpeechMessage(
                messageId, java.util.UUID.randomUUID(), "Player",
                java.util.UUID.randomUUID(), SpeechAct.STATEMENT,
                "Where is the stream?", 43L
        );
        PACConversationStateData data = new PACConversationStateData();
        data.record("Ash", "I saw a stream east of camp.");
        data.recordMessage(current);

        String retryContext = data.promptContextExcluding(messageId);

        assertTrue(retryContext.contains("I saw a stream east of camp."));
        assertFalse(retryContext.contains("Where is the stream?"));
    }

    @Test
    void dialogueHistorySurvivesEntityNbtSaveAndLoad() {
        PACConversationStateData original = new PACConversationStateData();
        original.record("Player", "There is a cave near the river.");
        original.record("Ash", "I haven't seen it. Show me where.");

        CompoundTag tag = new CompoundTag();
        original.save(tag);

        PACConversationStateData restored = new PACConversationStateData();
        restored.load(tag);

        assertEquals(original.snapshot(), restored.snapshot());
        assertTrue(restored.promptContext().contains("I haven't seen it."));
    }

    @Test
    void schemaOneConversationHistoryMigratesWithoutLosingTurns() {
        CompoundTag legacyRoot = new CompoundTag();
        CompoundTag legacyState = new CompoundTag();
        legacyState.putInt("schema", 1);
        ListTag legacyTurns = new ListTag();
        CompoundTag oldTurn = new CompoundTag();
        oldTurn.putString("speaker", "Flint");
        oldTurn.putString("text", "I saw a cave near the river.");
        legacyTurns.add(oldTurn);
        legacyState.put("turns", legacyTurns);
        legacyRoot.put("pac_conversation_state", legacyState);

        PACConversationStateData restored = new PACConversationStateData();
        restored.load(legacyRoot);

        assertEquals(1, restored.snapshot().size());
        assertEquals("Flint", restored.snapshot().get(0).speaker());
        assertEquals("I saw a cave near the river.", restored.snapshot().get(0).text());
        assertNull(restored.snapshot().get(0).messageId());
    }

    @Test
    void historyIsBoundedAndOldestTurnsAreDiscarded() {
        PACConversationStateData data = new PACConversationStateData();
        for (int index = 0; index < 20; index++) {
            data.record("Ash", "Turn " + index);
        }

        assertEquals(8, data.snapshot().size());
        assertFalse(data.promptContext().contains("Turn 0"));
        assertTrue(data.promptContext().contains("Turn 19"));
    }

    @Test
    void retryingTheSameTransportedMessageDoesNotDuplicateHistory() {
        java.util.UUID messageId = java.util.UUID.randomUUID();
        SpeechMessage message = new SpeechMessage(
                messageId, java.util.UUID.randomUUID(), "Player",
                java.util.UUID.randomUUID(), SpeechAct.STATEMENT,
                "There is water near the hill.", 42L
        );

        PACConversationStateData data = new PACConversationStateData();
        data.recordMessage(message);
        data.recordMessage(message);

        assertEquals(1, data.snapshot().size());
        assertEquals(messageId, data.snapshot().get(0).messageId());
    }

    @Test
    void transportedMessageIdsSurviveSaveLoadAndDeduplicateRetries() {
        java.util.UUID messageId = java.util.UUID.randomUUID();
        SpeechMessage message = new SpeechMessage(
                messageId, java.util.UUID.randomUUID(), "Player",
                java.util.UUID.randomUUID(), SpeechAct.STATEMENT,
                "I found a dry cave.", 84L
        );
        PACConversationStateData original = new PACConversationStateData();
        original.recordMessage(message);
        CompoundTag tag = new CompoundTag();
        original.save(tag);

        PACConversationStateData restored = new PACConversationStateData();
        restored.load(tag);
        restored.recordMessage(message);

        assertEquals(1, restored.snapshot().size());
        assertEquals(messageId, restored.snapshot().get(0).messageId());
    }

    @Test
    void retryRemainsDeduplicatedAfterItsTurnLeavesTheEightTurnWindow() {
        java.util.UUID messageId = java.util.UUID.randomUUID();
        SpeechMessage message = new SpeechMessage(
                messageId, java.util.UUID.randomUUID(), "Player",
                java.util.UUID.randomUUID(), SpeechAct.STATEMENT,
                "The water is east.", 25L
        );
        PACConversationStateData data = new PACConversationStateData();
        data.recordMessage(message);
        for (int index = 0; index < 12; index++) data.record("Ash", "Other turn " + index);

        data.recordMessage(message);

        assertEquals(8, data.snapshot().size());
        assertTrue(data.snapshot().stream().noneMatch(turn -> messageId.equals(turn.messageId())));
        assertFalse(data.promptContext().contains("The water is east."));
    }

    @Test
    void boundedPromptContextKeepsNewestCompleteTurnsInChronologicalOrder() {
        PACConversationStateData data = new PACConversationStateData();
        for (int index = 0; index < 8; index++) {
            data.record("Ash", "Turn " + index + " " + "x".repeat(80));
        }

        String context = data.promptContext(220);

        assertTrue(context.length() <= 220);
        assertFalse(context.contains("Turn 0"));
        assertTrue(context.contains("Turn 6"));
        assertTrue(context.contains("Turn 7"));
        assertTrue(context.indexOf("Turn 6") < context.indexOf("Turn 7"));
    }

    @Test
    void boundedReplyContextExcludesCurrentMessageAndRetainsNewestEarlierTurns() {
        PACConversationStateData data = new PACConversationStateData();
        for (int index = 0; index < 7; index++) {
            data.record("Ash", "Earlier turn " + index + " " + "y".repeat(80));
        }
        java.util.UUID currentId = java.util.UUID.randomUUID();
        SpeechMessage current = new SpeechMessage(
                currentId, java.util.UUID.randomUUID(), "Player",
                java.util.UUID.randomUUID(), SpeechAct.STATEMENT,
                "This is the current message and belongs in MESSAGE, not history.", 200L
        );
        data.recordMessage(current);

        String context = data.promptContextExcluding(currentId, 220);

        assertTrue(context.length() <= 220);
        assertFalse(context.contains("This is the current message"));
        assertFalse(context.contains("Earlier turn 0"));
        assertTrue(context.contains("Earlier turn 6"));
        assertTrue(context.contains("Earlier turn 5"));
        assertTrue(context.indexOf("Earlier turn 5") < context.indexOf("Earlier turn 6"));
    }

    @Test
    void retryIdsRemainDeduplicatedAfterSaveLoadAndWindowEviction() {
        java.util.UUID messageId = java.util.UUID.randomUUID();
        SpeechMessage message = new SpeechMessage(
                messageId, java.util.UUID.randomUUID(), "Player",
                java.util.UUID.randomUUID(), SpeechAct.STATEMENT,
                "There is a safe cave.", 26L
        );
        PACConversationStateData original = new PACConversationStateData();
        original.recordMessage(message);
        for (int index = 0; index < 12; index++) original.record("Flint", "Later turn " + index);
        CompoundTag tag = new CompoundTag();
        original.save(tag);

        PACConversationStateData restored = new PACConversationStateData();
        restored.load(tag);
        restored.recordMessage(message);

        assertEquals(8, restored.snapshot().size());
        assertTrue(restored.snapshot().stream().noneMatch(turn -> messageId.equals(turn.messageId())));
    }

    @Test
    void schemaTwoTurnIdsMigrateIntoTheIndependentRetryLedger() {
        java.util.UUID messageId = java.util.UUID.randomUUID();
        CompoundTag legacyRoot = new CompoundTag();
        CompoundTag legacyState = new CompoundTag();
        legacyState.putInt("schema", 2);
        ListTag legacyTurns = new ListTag();
        CompoundTag oldTurn = new CompoundTag();
        oldTurn.putString("speaker", "Player");
        oldTurn.putString("text", "Follow me to the river.");
        oldTurn.putUUID("messageId", messageId);
        legacyTurns.add(oldTurn);
        legacyState.put("turns", legacyTurns);
        legacyRoot.put("pac_conversation_state", legacyState);

        PACConversationStateData restored = new PACConversationStateData();
        restored.load(legacyRoot);
        SpeechMessage retry = new SpeechMessage(
                messageId, java.util.UUID.randomUUID(), "Player",
                java.util.UUID.randomUUID(), SpeechAct.STATEMENT,
                "Follow me to the river.", 27L
        );
        restored.recordMessage(retry);

        assertEquals(1, restored.snapshot().size());
    }

    @Test
    void transportedMessageIdsRemainQueryableAfterSaveLoadAndTextEviction() {
        java.util.UUID messageId = java.util.UUID.randomUUID();
        SpeechMessage message = new SpeechMessage(
                messageId, java.util.UUID.randomUUID(), "Player",
                java.util.UUID.randomUUID(), SpeechAct.STATEMENT,
                "The path is clear.", 40L
        );
        PACConversationStateData original = new PACConversationStateData();
        original.recordMessage(message);
        for (int index = 0; index < 12; index++) original.record("Ash", "Another turn " + index);
        assertTrue(original.hasRecordedMessageId(messageId));

        CompoundTag tag = new CompoundTag();
        original.save(tag);
        PACConversationStateData restored = new PACConversationStateData();
        restored.load(tag);

        assertTrue(restored.hasRecordedMessageId(messageId));
        assertFalse(restored.hasRecordedMessageId(java.util.UUID.randomUUID()));
    }

    @Test
    void differentMessagesWithIdenticalTextRemainSeparateTurns() {
        PACConversationStateData data = new PACConversationStateData();
        java.util.UUID speaker = java.util.UUID.randomUUID();
        java.util.UUID recipient = java.util.UUID.randomUUID();
        data.recordMessage(new SpeechMessage(java.util.UUID.randomUUID(), speaker, "Player",
                recipient, SpeechAct.STATEMENT, "Look over there.", 10L));
        data.recordMessage(new SpeechMessage(java.util.UUID.randomUUID(), speaker, "Player",
                recipient, SpeechAct.STATEMENT, "Look over there.", 11L));

        assertEquals(2, data.snapshot().size());
    }

    @Test
    void silenceAndEmptyTurnsAreNotStored() {
        PACConversationStateData data = new PACConversationStateData();
        data.record("Ash", "[SILENCE]");
        data.record("Player", "  ");
        data.record("Flint", "We should check the stream.");

        assertEquals(1, data.snapshot().size());
        assertEquals("We should check the stream.", data.snapshot().get(0).text());
    }
}
