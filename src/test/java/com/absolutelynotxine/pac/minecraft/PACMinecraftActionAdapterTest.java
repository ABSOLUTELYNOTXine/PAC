package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACMinecraftActionAdapterTest {
    @Test
    void forwardAndStrafeAreEncodedRelativeToHeadYaw() {
        float[] forward = PACMinecraftActionAdapter.encodeMoveTarget(0.0D, 1.0D, 0.0F, false);
        assertEquals(1.0F, forward[0], 1.0e-6F);
        assertEquals(0.0F, forward[1], 1.0e-6F);

        float[] right = PACMinecraftActionAdapter.encodeMoveTarget(1.0D, 0.0D, 0.0F, false);
        assertEquals(0.0F, right[0], 1.0e-6F);
        assertEquals(1.0F, right[1], 1.0e-6F);
    }

    @Test
    void yawRotatesTheMovementBasis() {
        float[] forwardFacingWest = PACMinecraftActionAdapter.encodeMoveTarget(
                -1.0D, 0.0D, 90.0F, false);
        assertEquals(1.0F, forwardFacingWest[0], 1.0e-6F);
        assertEquals(0.0F, forwardFacingWest[1], 1.0e-6F);

        float[] rightFacingWest = PACMinecraftActionAdapter.encodeMoveTarget(
                0.0D, -1.0D, 90.0F, false);
        assertEquals(0.0F, rightFacingWest[0], 1.0e-6F);
        assertEquals(1.0F, rightFacingWest[1], 1.0e-6F);
    }

    @Test
    void sprintUsesOnlyTheSprintChannelAndUnimplementedActionsStayZero() {
        float[] action = PACMinecraftActionAdapter.encodeMoveTarget(0.0D, 3.0D, 0.0F, true);
        assertEquals(1.0F, action[0], 1.0e-6F);
        assertEquals(1.0F, action[11], 1.0e-6F);
        for (int index = 2; index <= 10; index++) {
            assertEquals(0.0F, action[index], 1.0e-6F);
        }
    }

    @Test
    void zeroLengthTargetsProduceNoMovement() {
        float[] action = PACMinecraftActionAdapter.encodeMoveTarget(0.0D, 0.0D, 127.0F, true);
        assertEquals(0.0F, action[0]);
        assertEquals(0.0F, action[1]);
        assertEquals(1.0F, action[11]);
    }

    @Test
    void snapshotIsDefensiveAndStopClearsAllChannels() {
        PACMinecraftActionAdapter adapter = new PACMinecraftActionAdapter();
        adapter.recordMoveTarget(0.0D, 1.0D, 0.0F, true);
        float[] snapshot = adapter.snapshot();
        assertEquals(1.0F, snapshot[0]);
        snapshot[0] = -99.0F;
        assertEquals(1.0F, adapter.snapshot()[0]);

        adapter.recordStop();
        float[] stopped = adapter.snapshot();
        for (float value : stopped) assertEquals(0.0F, value);
    }
}
