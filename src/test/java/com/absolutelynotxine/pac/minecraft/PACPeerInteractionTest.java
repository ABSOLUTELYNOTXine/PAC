package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

class PACPeerInteractionTest {
    @Test
    void creativeAndSpectatorPlayersAreNotSocialApproachTargets() {
        assertTrue(PACSocialContact.isEligibleConversationPlayer(true, true, false, false));
        assertFalse(PACSocialContact.isEligibleConversationPlayer(false, true, false, false));
        assertFalse(PACSocialContact.isEligibleConversationPlayer(true, false, false, false));
        assertFalse(PACSocialContact.isEligibleConversationPlayer(true, true, true, false));
        assertFalse(PACSocialContact.isEligibleConversationPlayer(true, true, false, true));
    }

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

    @Test
    void conversationContactRequiresProximityFacingAndClearSight() {
        assertTrue(PACSocialContact.canSpeak(9.0D, 0.8D, true));
        assertFalse(PACSocialContact.canSpeak(25.0D, 0.8D, true));
        assertFalse(PACSocialContact.canSpeak(9.0D, 0.2D, true));
        assertFalse(PACSocialContact.canSpeak(9.0D, 0.8D, false));
    }

    @Test
    void contactBoundariesAreInclusiveAndRejectInvalidValues() {
        assertTrue(PACSocialContact.inRange(4.5D * 4.5D));
        assertFalse(PACSocialContact.inRange(Double.NaN));
        assertFalse(PACSocialContact.inRange(-1.0D));
        assertFalse(PACSocialContact.isFacing(Double.NaN));
        assertFalse(PACSocialContact.isFacing(0.49D));
        assertTrue(PACSocialContact.isFacing(0.50D));
    }
}
