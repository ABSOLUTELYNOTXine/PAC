package com.absolutelynotxine.pac.minecraft;

import net.minecraft.util.Mth;

/**
 * Partial 12-value PAC Lab v2 motor encoder.
 *
 * The current Forge body issues directional MoveControl targets and an
 * optional native sprint modifier. Those are represented in channels 0, 1
 * and 11. Turn/look, jump, mine, place, use and hotbar actions stay zero until
 * the body has real commands for them; no synthetic actions are invented.
 */
public final class PACMinecraftActionAdapter {
    public static final int ACTION_SIZE = 12;
    private static final double VECTOR_EPSILON_SQUARED = 1.0E-10D;

    private final float[] currentAction = new float[ACTION_SIZE];

    /** Records the directional target actually sent to MoveControl. */
    public synchronized void recordMoveTarget(
            PACSubjectEntity subject,
            double targetX,
            double targetZ,
            boolean sprint
    ) {
        if (subject == null) {
            clear();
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
        System.arraycopy(encoded, 0, currentAction, 0, ACTION_SIZE);
    }

    /** Stops movement and sprint channels without fabricating other actions. */
    public synchronized void recordStop() {
        for (int index = 0; index < ACTION_SIZE; index++) currentAction[index] = 0.0F;
    }

    public synchronized void clear() {
        recordStop();
    }

    /** Defensive snapshot suitable for an asynchronous PACBrain request. */
    public synchronized float[] snapshot() {
        return currentAction.clone();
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

            // Forward = (-sin(yaw), +cos(yaw)); right = (+cos(yaw), +sin(yaw)).
            double forward = -Math.sin(yaw) * x + Math.cos(yaw) * z;
            double strafe = Math.cos(yaw) * x + Math.sin(yaw) * z;
            action[0] = Mth.clamp((float) forward, -1.0F, 1.0F);
            action[1] = Mth.clamp((float) strafe, -1.0F, 1.0F);
        }
        action[11] = sprint ? 1.0F : 0.0F;
        return action;
    }
}
