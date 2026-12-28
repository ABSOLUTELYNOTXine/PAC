package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACMovementPolicyTest {
    @Test
    void walkingUsesThePlayerBaselineWithoutAHiddenPerIntentMultiplier() {
        assertEquals(1.0D, PACMovementPolicy.PLAYER_WALK_MOVE_MODIFIER, 1.0e-9);
        assertEquals(0.23D, PACMovementPolicy.PLAYER_EQUIVALENT_MOVEMENT_SPEED, 1.0e-9);
    }

    @Test
    void socialSprintRequiresAVisibleMovingAwayTargetAndHighSocialDrive() {
        assertTrue(PACMovementPolicy.shouldSprintForSocial(14.0D, 0.08D, 0.85D, true));
        assertFalse(PACMovementPolicy.shouldSprintForSocial(14.0D, 0.0D, 0.85D, true));
        assertFalse(PACMovementPolicy.shouldSprintForSocial(14.0D, 0.08D, 0.55D, true));
        assertFalse(PACMovementPolicy.shouldSprintForSocial(14.0D, 0.08D, 0.85D, false));
        assertFalse(PACMovementPolicy.shouldSprintForSocial(5.0D, 0.08D, 0.85D, true));
    }

    @Test
    void explorationSprintRequiresBothLongDistanceAndHighCuriosity() {
        assertTrue(PACMovementPolicy.shouldSprintForExploration(11.0D, 0.90D, true));
        assertFalse(PACMovementPolicy.shouldSprintForExploration(11.0D, 0.40D, true));
        assertFalse(PACMovementPolicy.shouldSprintForExploration(5.0D, 0.90D, true));
        assertFalse(PACMovementPolicy.shouldSprintForExploration(11.0D, 0.90D, false));
    }

    @Test
    void itemSprintIsReservedForUrgentExpiringItems() {
        assertTrue(PACMovementPolicy.shouldSprintForItem(8.0D, 5_900, 6_000, true));
        assertFalse(PACMovementPolicy.shouldSprintForItem(8.0D, 4_000, 6_000, true));
        assertFalse(PACMovementPolicy.shouldSprintForItem(3.0D, 5_900, 6_000, true));
        assertFalse(PACMovementPolicy.shouldSprintForItem(8.0D, 5_900, 6_000, false));
        assertFalse(PACMovementPolicy.shouldSprintForItem(8.0D, 5_900, -1, true));
        assertFalse(PACMovementPolicy.shouldSprintForItem(8.0D, 6_001, 6_000, true));
    }
}
