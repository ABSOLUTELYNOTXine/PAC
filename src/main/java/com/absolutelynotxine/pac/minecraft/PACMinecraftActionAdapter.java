package com.absolutelynotxine.pac.minecraft;

import net.minecraft.util.Mth;

/**
 * Partial 12-value PAC Lab v2 motor encoder.
 *
 * The Forge body issues world-space MoveControl targets and an optional native
 * sprint modifier. These pending commands are sealed after the next vanilla
 * entity tick. The target is then projected into the subject's actual updated
 * head-yaw basis, matching PAC Lab's order: rotate first, move second.
 *
 * Turn/look are measured from actual rotation delta. The current selected
 * slot is encoded in the first three one-hot hotbar channels, but PACBrain
 * does not yet choose or apply a new selection. Jump, mine, place and use
 * actions have no direct body commands and remain zero.
 */
public final class PACMinecraftActionAdapter {
    public static final int ACTION_SIZE = 12;
    private static final double VECTOR_EPSILON_SQUARED = 1.0E-10D;
    private static final float PAC_YAW_RADIANS_PER_ACTION = 0.12F;
    private static final float PAC_PITCH_RADIANS_PER_ACTION = 0.08F;

    private final float[] executedAction = new float[ACTION_SIZE];
    private double pendingDirectionX;
    private double pendingDirectionZ;
    private boolean pendingMovement;
    private boolean pendingSprint;
    private boolean pendingJump;
    private float previousHeadYaw;
    private float previousPitch;
    private boolean previousLookInitialized;

    /** Records the world-space target sent to MoveControl for the next tick. */
    public synchronized void recordMoveTarget(
            PACSubjectEntity subject,
            double targetX,
            double targetZ,
            boolean sprint
    ) {
        if (subject == null) {
            recordStop();
            return;
        }
        recordMoveTarget(targetX - subject.getX(), targetZ - subject.getZ(), sprint);
    }

    /** Stores the requested horizontal world direction until the next body tick completes. */
    public synchronized void recordMoveTarget(
            double deltaX,
            double deltaZ,
            boolean sprint
    ) {
        double lengthSquared = deltaX * deltaX + deltaZ * deltaZ;
        if (!Double.isFinite(lengthSquared) || lengthSquared < VECTOR_EPSILON_SQUARED) {
            pendingDirectionX = 0.0D;
            pendingDirectionZ = 0.0D;
            pendingMovement = false;
            pendingSprint = false;
            return;
        }
        double inverseLength = 1.0D / Math.sqrt(lengthSquared);
        pendingDirectionX = deltaX * inverseLength;
        pendingDirectionZ = deltaZ * inverseLength;
        pendingMovement = true;
        pendingSprint = sprint;
    }

    /**
     * Seals the last movement request as the action that produced the current
     * body state. Movement is projected using the actual post-tick head yaw,
     * because PAC Lab applies yaw before its movement step.
     */
    public synchronized void beginTick(PACSubjectEntity subject) {
        if (subject == null) {
            recordStop();
            clearExecutedAction();
            return;
        }
        beginTick(subject.getYHeadRot(), subject.getXRot());
        int hotbarChannel = hotbarActionChannel(subject.selectedHotbarSlot());
        if (hotbarChannel >= 0) executedAction[hotbarChannel] = 1.0F;
    }

    /** Pure rotation-input boundary, package-visible for deterministic tests. */
    synchronized void beginTick(float currentHeadYaw, float currentPitch) {
        clearExecutedAction();
        if (pendingJump) executedAction[4] = 1.0F;
        pendingJump = false;
        if (pendingMovement) {
            projectMovement(pendingDirectionX, pendingDirectionZ, currentHeadYaw, executedAction);
            executedAction[11] = pendingSprint ? 1.0F : 0.0F;
        }
        clearPendingMovement();

        if (!previousLookInitialized) {
            previousHeadYaw = currentHeadYaw;
            previousPitch = currentPitch;
            previousLookInitialized = true;
            return;
        }

        float yawDelta = Mth.wrapDegrees(currentHeadYaw - previousHeadYaw);
        float pitchDelta = currentPitch - previousPitch;
        executedAction[2] = encodeYawDelta(yawDelta);
        executedAction[3] = encodePitchDelta(pitchDelta);
        previousHeadYaw = currentHeadYaw;
        previousPitch = currentPitch;
    }

    /** Records a real vanilla jump for the next sensory/action transition. */
    public synchronized void recordJump() {
        pendingJump = true;
    }

    /** Stops pending movement and sprint output for the next tick. */
    public synchronized void recordStop() {
        clearPendingMovement();
    }

    public synchronized void clear() {
        clearPendingMovement();
        pendingJump = false;
        clearExecutedAction();
        previousLookInitialized = false;
        previousHeadYaw = 0.0F;
        previousPitch = 0.0F;
    }

    /** Defensive snapshot of the command that produced the latest observation. */
    public synchronized float[] snapshot() {
        return executedAction.clone();
    }

    /**
     * Converts a world-space horizontal direction into body-relative forward
     * and strafe values at a specified head yaw.
     */
    public static float[] encodeMoveTarget(
            double deltaX,
            double deltaZ,
            float headYawDegrees,
            boolean sprint
    ) {
        float[] action = new float[ACTION_SIZE];
        action[11] = sprint ? 1.0F : 0.0F;
        double lengthSquared = deltaX * deltaX + deltaZ * deltaZ;
        if (Double.isFinite(lengthSquared) && lengthSquared >= VECTOR_EPSILON_SQUARED) {
            double inverseLength = 1.0D / Math.sqrt(lengthSquared);
            projectMovement(
                    deltaX * inverseLength,
                    deltaZ * inverseLength,
                    headYawDegrees,
                    action
            );
        }
        return action;
    }

    private static void projectMovement(
            double directionX,
            double directionZ,
            float headYawDegrees,
            float[] action
    ) {
        double yaw = Math.toRadians(headYawDegrees);
        // Keep the basis identical to PAC Lab's forward/right vectors.
        double forward = -Math.sin(yaw) * directionX + Math.cos(yaw) * directionZ;
        double strafe = Math.cos(yaw) * directionX + Math.sin(yaw) * directionZ;
        action[0] = Mth.clamp((float) forward, -1.0F, 1.0F);
        action[1] = Mth.clamp((float) strafe, -1.0F, 1.0F);
    }

    /** Schema-v2 has only three one-hot hotbar channels; later slots await schema v3. */
    static int hotbarActionChannel(int selectedSlot) {
        return selectedSlot >= 0 && selectedSlot < 3 ? 8 + selectedSlot : -1;
    }

    /** Encodes an executed Minecraft head-yaw change into PAC Lab's turn channel. */
    public static float encodeYawDelta(float deltaDegrees) {
        return Mth.clamp(
                (float) Math.toRadians(deltaDegrees) / PAC_YAW_RADIANS_PER_ACTION,
                -1.0F, 1.0F
        );
    }

    /** PAC Lab pitch is positive up; Minecraft's entity pitch is positive down. */
    public static float encodePitchDelta(float deltaMinecraftDegrees) {
        return Mth.clamp(
                -(float) Math.toRadians(deltaMinecraftDegrees) / PAC_PITCH_RADIANS_PER_ACTION,
                -1.0F, 1.0F
        );
    }

    private void clearPendingMovement() {
        pendingDirectionX = 0.0D;
        pendingDirectionZ = 0.0D;
        pendingMovement = false;
        pendingSprint = false;
    }

    private void clearExecutedAction() {
        for (int index = 0; index < ACTION_SIZE; index++) executedAction[index] = 0.0F;
    }
}
