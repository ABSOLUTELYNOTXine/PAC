package com.absolutelynotxine.pac.minecraft;

import net.minecraft.util.Mth;

/**
 * Partial 12-value PAC Lab v2 motor encoder.
 *
 * The current Forge body issues directional MoveControl targets and an
 * optional native sprint modifier. Those are queued for the next simulation
 * tick. At the next tick, the adapter promotes them to the executed action
 * paired with the new observation and measures the actual head rotation.
 *
 * Turn/look, jump, mine, place, use and hotbar actions have no direct body
 * commands yet. Turn/look channels are estimated from actual rotation delta;
 * the other unsupported channels remain zero rather than inventing actions.
 */
public final class PACMinecraftActionAdapter {
    public static final int ACTION_SIZE = 12;
    private static final double VECTOR_EPSILON_SQUARED = 1.0E-10D;
    private static final float PAC_YAW_RADIANS_PER_ACTION = 0.12F;
    private static final float PAC_PITCH_RADIANS_PER_ACTION = 0.08F;

    private final float[] pendingAction = new float[ACTION_SIZE];
    private final float[] executedAction = new float[ACTION_SIZE];
    private float previousHeadYaw;
    private float previousPitch;
    private boolean previousLookInitialized;

    /** Records the directional target actually sent to MoveControl for the next tick. */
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
        recordMoveTarget(
                targetX - subject.getX(),
                targetZ - subject.getZ(),
                subject.getYHeadRot(),
                sprint
        );
    }

    /** Records a world-space movement vector relative to a supplied head yaw. */
    public synchronized void recordMoveTarget(
            double deltaX,
            double deltaZ,
            float headYawDegrees,
            boolean sprint
    ) {
        float[] encoded = encodeMoveTarget(deltaX, deltaZ, headYawDegrees, sprint);
        pendingAction[0] = encoded[0];
        pendingAction[1] = encoded[1];
        pendingAction[11] = encoded[11];
    }

    /**
     * Called once after vanilla entity ticking and before the next motor command
     * is selected. It seals the prior command as the action that produced the
     * current body state and observes actual look rotation.
     */
    public synchronized void beginTick(PACSubjectEntity subject) {
        if (subject == null) {
            recordStop();
            return;
        }
        beginTick(subject.getYHeadRot(), subject.getXRot());
    }

    /** Pure rotation-input boundary, package-visible for deterministic tests. */
    synchronized void beginTick(float currentHeadYaw, float currentPitch) {
        System.arraycopy(pendingAction, 0, executedAction, 0, ACTION_SIZE);
        clearArray(pendingAction);

        if (!previousLookInitialized) {
            previousHeadYaw = currentHeadYaw;
            previousPitch = currentPitch;
            previousLookInitialized = true;
            executedAction[2] = 0.0F;
            executedAction[3] = 0.0F;
            return;
        }

        float yawDelta = Mth.wrapDegrees(currentHeadYaw - previousHeadYaw);
        float pitchDelta = currentPitch - previousPitch;
        executedAction[2] = encodeYawDelta(yawDelta);
        executedAction[3] = encodePitchDelta(pitchDelta);
        previousHeadYaw = currentHeadYaw;
        previousPitch = currentPitch;
    }

    /** Stops pending movement and sprint output for the next tick. */
    public synchronized void recordStop() {
        pendingAction[0] = 0.0F;
        pendingAction[1] = 0.0F;
        pendingAction[11] = 0.0F;
    }

    public synchronized void clear() {
        clearArray(pendingAction);
        clearArray(executedAction);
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
     * and strafe motor values. Yaw uses Minecraft's head rotation convention.
     */
    public static float[] encodeMoveTarget(
            double deltaX,
            double deltaZ,
            float headYawDegrees,
            boolean sprint
    ) {
        float[] action = new float[ACTION_SIZE];
        double lengthSquared = deltaX * deltaX + deltaZ * deltaZ;
        if (lengthSquared >= VECTOR_EPSILON_SQUARED) {
            double inverseLength = 1.0D / Math.sqrt(lengthSquared);
            double x = deltaX * inverseLength;
            double z = deltaZ * inverseLength;
            double yaw = Math.toRadians(headYawDegrees);

            // Keep the basis identical to PAC Lab's forward/right vectors.
            double forward = -Math.sin(yaw) * x + Math.cos(yaw) * z;
            double strafe = Math.cos(yaw) * x + Math.sin(yaw) * z;
            action[0] = Mth.clamp((float) forward, -1.0F, 1.0F);
            action[1] = Mth.clamp((float) strafe, -1.0F, 1.0F);
        }
        action[11] = sprint ? 1.0F : 0.0F;
        return action;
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

    private static void clearArray(float[] values) {
        for (int index = 0; index < values.length; index++) values[index] = 0.0F;
    }
}
