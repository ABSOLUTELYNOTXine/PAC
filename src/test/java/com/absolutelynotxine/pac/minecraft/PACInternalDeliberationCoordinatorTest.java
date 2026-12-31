package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

final class PACInternalDeliberationCoordinatorTest {
    @Test
    void privateReviewRequiresAnAliveQuietSubjectWithAnOpenIntention() {
        assertTrue(PACInternalDeliberationCoordinator.canReviewWhenQuiet(
                true, false, false, false, true));

        assertFalse(PACInternalDeliberationCoordinator.canReviewWhenQuiet(
                false, false, false, false, true));
        assertFalse(PACInternalDeliberationCoordinator.canReviewWhenQuiet(
                true, true, false, false, true));
        assertFalse(PACInternalDeliberationCoordinator.canReviewWhenQuiet(
                true, false, true, false, true));
        assertFalse(PACInternalDeliberationCoordinator.canReviewWhenQuiet(
                true, false, false, true, true));
        assertFalse(PACInternalDeliberationCoordinator.canReviewWhenQuiet(
                true, false, false, false, false));
    }

    @Test
    void privateReviewSlotsAreDeterministicAndStaggeredBySubjectIdentity() {
        UUID first = UUID.fromString("00000000-0000-0000-0000-000000000101");
        UUID second = UUID.fromString("00000000-0000-0000-0000-000000000202");
        long interval = 600L;
        long firstPhase = Integer.toUnsignedLong(first.hashCode()) % interval;
        long secondPhase = Integer.toUnsignedLong(second.hashCode()) % interval;

        assertTrue(PACInternalDeliberationCoordinator.isReviewSlot(first, firstPhase, interval));
        assertTrue(PACInternalDeliberationCoordinator.isReviewSlot(
                first, firstPhase + interval, interval));
        assertFalse(PACInternalDeliberationCoordinator.isReviewSlot(
                first, firstPhase + 1L, interval));
        assertNotEquals(firstPhase, secondPhase);
        assertFalse(PACInternalDeliberationCoordinator.isReviewSlot(null, firstPhase, interval));
        assertFalse(PACInternalDeliberationCoordinator.isReviewSlot(first, firstPhase, 0L));
        assertFalse(PACInternalDeliberationCoordinator.isReviewSlot(first, -1L, interval));
    }
}
