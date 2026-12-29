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
        assertEquals(-1.0F, rightFacingWest[1], 1.0e-6F);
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
    void executedActionSnapshotIsDefensiveAndMovementIsPairedWithNextTick() {
        PACMinecraftActionAdapter adapter = new PACMinecraftActionAdapter();
        adapter.recordMoveTarget(0.0D, 1.0D, true);
        adapter.beginTick(0.0F, 0.0F);
        float[] snapshot = adapter.snapshot();
        assertEquals(1.0F, snapshot[0]);
        assertEquals(1.0F, snapshot[11]);
        snapshot[0] = -99.0F;
        assertEquals(1.0F, adapter.snapshot()[0]);

        adapter.recordStop();
        adapter.beginTick(0.0F, 0.0F);
        float[] stopped = adapter.snapshot();
        assertEquals(0.0F, stopped[0]);
        assertEquals(0.0F, stopped[1]);
        assertEquals(0.0F, stopped[11]);
    }

    @Test
    void movementUsesThePostTurnYawBasisLikePacLab() {
        PACMinecraftActionAdapter adapter = new PACMinecraftActionAdapter();
        adapter.beginTick(0.0F, 0.0F);

        double turnRadians = 0.12D;
        double movementX = -Math.sin(turnRadians);
        double movementZ = Math.cos(turnRadians);
        adapter.recordMoveTarget(movementX, movementZ, true);
        adapter.beginTick((float) Math.toDegrees(turnRadians), 0.0F);

        float[] action = adapter.snapshot();
        assertEquals(1.0F, action[0], 1.0e-5F);
        assertEquals(0.0F, action[1], 1.0e-5F);
        assertEquals(1.0F, action[2], 1.0e-5F);
        assertEquals(1.0F, action[11], 1.0e-6F);
    }

    @Test
    void actualHeadRotationIsEncodedAsTurnAndLookAction() {
        PACMinecraftActionAdapter adapter = new PACMinecraftActionAdapter();
        adapter.beginTick(0.0F, 0.0F);
        adapter.beginTick((float) Math.toDegrees(0.12D),
                (float) -Math.toDegrees(0.08D));
        float[] action = adapter.snapshot();
        assertEquals(1.0F, action[2], 1.0e-5F);
        assertEquals(1.0F, action[3], 1.0e-5F);
    }

    @Test
    void aRealJumpIsRecordedOnTheNextActionTickExactlyOnce() {
        PACMinecraftActionAdapter adapter = new PACMinecraftActionAdapter();
        adapter.beginTick(0.0F, 0.0F);
        adapter.recordJump();

        adapter.beginTick(0.0F, 0.0F);
        float[] jumped = adapter.snapshot();
        assertEquals(1.0F, jumped[4], 1.0e-6F);
        assertEquals(0.0F, jumped[5], 1.0e-6F);
        assertEquals(0.0F, jumped[6], 1.0e-6F);
        assertEquals(0.0F, jumped[7], 1.0e-6F);

        adapter.beginTick(0.0F, 0.0F);
        assertEquals(0.0F, adapter.snapshot()[4], 1.0e-6F);
    }

    @Test
    void jumpCanBeRecordedAlongsideMovementAndSprint() {
        PACMinecraftActionAdapter adapter = new PACMinecraftActionAdapter();
        adapter.recordMoveTarget(0.0D, 1.0D, true);
        adapter.recordJump();
        adapter.beginTick(0.0F, 0.0F);

        float[] action = adapter.snapshot();
        assertEquals(1.0F, action[0], 1.0e-6F);
        assertEquals(1.0F, action[4], 1.0e-6F);
        assertEquals(1.0F, action[11], 1.0e-6F);
    }

    @Test
    void turnAndPitchEncodersClampToTheTrainedActionRange() {
        assertEquals(1.0F, PACMinecraftActionAdapter.encodeYawDelta(90.0F));
        assertEquals(-1.0F, PACMinecraftActionAdapter.encodeYawDelta(-90.0F));
        assertEquals(1.0F, PACMinecraftActionAdapter.encodePitchDelta(-90.0F));
        assertEquals(-1.0F, PACMinecraftActionAdapter.encodePitchDelta(90.0F));
    }
}
