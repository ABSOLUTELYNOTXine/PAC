package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACSpeechNetworkTest {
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
}
