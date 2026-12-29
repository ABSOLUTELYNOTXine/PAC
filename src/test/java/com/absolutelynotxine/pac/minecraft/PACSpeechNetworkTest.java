package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.communication.SpeechAct;
import com.absolutelynotxine.pac.communication.SpeechMessage;
import net.minecraft.nbt.ListTag;

import java.util.UUID;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACSpeechNetworkTest {
    @Test
    void inboxContainsEachTransportedMessageIdOnlyOnce() {
        UUID speaker = UUID.randomUUID();
        UUID recipient = UUID.randomUUID();
        SpeechMessage first = new SpeechMessage(
                UUID.randomUUID(), speaker, "Player", recipient,
                SpeechAct.STATEMENT, "Look at the ridge.", 100L
        );
        SpeechMessage second = new SpeechMessage(
                UUID.randomUUID(), speaker, "Player", recipient,
                SpeechAct.STATEMENT, "Look at the ridge.", 101L
        );
        ListTag inbox = new ListTag();
        inbox.add(first.save());

        assertTrue(PACSpeechNetwork.containsMessageId(inbox, first.messageId()));
        assertFalse(PACSpeechNetwork.containsMessageId(inbox, second.messageId()));
        assertFalse(PACSpeechNetwork.containsMessageId(inbox, UUID.randomUUID()));
    }

    @Test
    void emptyInboxDoesNotClaimAnAlreadyQueuedMessage() {
        assertFalse(PACSpeechNetwork.containsMessageId(new ListTag(), UUID.randomUUID()));
        assertFalse(PACSpeechNetwork.containsMessageId(null, UUID.randomUUID()));
    }

    @Test
    void reportReliabilityMustFallOnEveryRetelling() {
        double firstHand = PACSpeechNetwork.nextSocialReportReliability(true, 0.0D);
        double firstRetelling = PACSpeechNetwork.nextSocialReportReliability(false, firstHand);
        double secondRetelling = PACSpeechNetwork.nextSocialReportReliability(false, firstRetelling);
        assertEquals(0.85D, firstHand, 1.0e-9D);
        assertEquals(0.55D, firstRetelling, 1.0e-9D);
        assertTrue(secondRetelling < firstRetelling);
    }

    @Test
    void weakSecondHandReportsCanTravelButRequireGroundedProvenance() {
        assertTrue(PACSpeechNetwork.canRetellSocialReport(false, true, 0.0226D));
        assertFalse(PACSpeechNetwork.canRetellSocialReport(false, true, 0.009D));
        assertFalse(PACSpeechNetwork.canRetellSocialReport(false, false, 1.0D));
        assertTrue(PACSpeechNetwork.canRetellSocialReport(true, false, 0.25D));
        assertFalse(PACSpeechNetwork.canRetellSocialReport(true, false, 0.24D));
    }

    @Test
    void pendingMessagesRemainValidUntilTheirAgeLimit() {
        assertFalse(PACSpeechNetwork.isMessageExpired(100L, 100L));
        assertFalse(PACSpeechNetwork.isMessageExpired(1300L, 100L));
        assertTrue(PACSpeechNetwork.isMessageExpired(1301L, 100L));
    }

    @Test
    void aFutureDatedMessageIsNotExpiredByClockSkew() {
        assertFalse(PACSpeechNetwork.isMessageExpired(99L, 100L));
    }

    @Test
    void pendingMessageLifetimeIsBoundedToOneMinute() {
        assertEquals(1200L, PACSpeechNetwork.MAX_PENDING_MESSAGE_AGE_TICKS);
    }

    @Test
    void recipeDemonstrationRequiresAVisibleLiveSubjectAndSupportedOutput() {
        assertTrue(PACSpeechEvents.shouldLearnCraftingRecipe(
                true, true, true, true, false
        ));
        assertFalse(PACSpeechEvents.shouldLearnCraftingRecipe(
                false, true, true, true, false
        ));
        assertFalse(PACSpeechEvents.shouldLearnCraftingRecipe(
                true, false, true, true, false
        ));
        assertFalse(PACSpeechEvents.shouldLearnCraftingRecipe(
                true, true, false, true, false
        ));
        assertFalse(PACSpeechEvents.shouldLearnCraftingRecipe(
                true, true, true, false, false
        ));
        assertFalse(PACSpeechEvents.shouldLearnCraftingRecipe(
                true, true, true, true, true
        ));
    }
}
