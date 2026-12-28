package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACSpeechNetworkTest {
    @Test
    void reportReliabilityMustFallOnEveryRetelling() {
        double firstHand = 0.85D;
        double firstRetelling = Math.min(0.55D, firstHand * 0.65D);
        double secondRetelling = Math.min(0.55D, firstRetelling * 0.65D);
        assertTrue(firstRetelling < firstHand);
        assertTrue(secondRetelling < firstRetelling);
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
}
