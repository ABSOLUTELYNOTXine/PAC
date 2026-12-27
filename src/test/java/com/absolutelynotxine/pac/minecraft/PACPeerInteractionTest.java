package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

class PACPeerInteractionTest {
    @Test
    void onlyTheLowerUuidCanInitiateAPeerConversation() {
        UUID lower = new UUID(0L, 1L);
        UUID higher = new UUID(0L, 2L);

        assertTrue(PACPeerInteraction.shouldInitiate(lower, higher));
        assertFalse(PACPeerInteraction.shouldInitiate(higher, lower));
        assertFalse(PACPeerInteraction.shouldInitiate(lower, lower));
    }

    @Test
    void eachPeerPairCanBeRetriedOnlyAfterItsCooldown() {
        assertTrue(PACPeerInteraction.cooldownElapsed(0L, 0L));
        assertFalse(PACPeerInteraction.cooldownElapsed(1599L, 1000L));
        assertTrue(PACPeerInteraction.cooldownElapsed(1600L, 1000L));
        assertFalse(PACPeerInteraction.cooldownElapsed(900L, 1000L));
    }

    @Test
    void missingIdentityCannotInitiateAConversation() {
        UUID known = UUID.randomUUID();
        assertFalse(PACPeerInteraction.shouldInitiate(null, known));
        assertFalse(PACPeerInteraction.shouldInitiate(known, null));
    }
}
