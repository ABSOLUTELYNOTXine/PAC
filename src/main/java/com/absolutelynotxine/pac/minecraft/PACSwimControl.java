package com.absolutelynotxine.pac.minecraft;

import net.minecraft.world.phys.Vec3;

/**
 * Bounded three-dimensional steering for PAC subjects inside water.
 *
 * The controller does not reveal route geometry or teleport the body. It
 * converts a currently perceived target into a smooth velocity adjustment;
 * Minecraft remains responsible for collision and physical movement.
 */
public final class PACSwimControl {
    public static final double PLAYER_SWIM_HORIZONTAL_SPEED = 0.115D;
    public static final double PLAYER_SWIM_VERTICAL_SPEED = 0.090D;
    public static final double STEERING_ACCELERATION = 0.22D;

    private static final double EPSILON_SQUARED = 1.0E-8D;
    private static final double IDLE_HORIZONTAL_DAMPING = 0.62D;
    private static final double IDLE_VERTICAL_DAMPING = 0.30D;

    private PACSwimControl() {
    }

    /**
     * Steers toward a target in all three axes. The result is acceleration
     * limited and velocity capped, so a target change does not instantly snap
     * the subject into a new direction.
     */
    public static Vec3 steer(Vec3 currentVelocity, Vec3 targetDelta) {
        Vec3 current = finiteOrZero(currentVelocity);
        if (targetDelta == null || !isFinite(targetDelta)
                || targetDelta.lengthSqr() <= EPSILON_SQUARED) {
            return idle(current);
        }

        Vec3 direction = targetDelta.normalize();
        Vec3 desired = new Vec3(
                direction.x * PLAYER_SWIM_HORIZONTAL_SPEED,
                direction.y * PLAYER_SWIM_VERTICAL_SPEED,
                direction.z * PLAYER_SWIM_HORIZONTAL_SPEED
        );
        desired = capHorizontal(desired, PLAYER_SWIM_HORIZONTAL_SPEED);
        desired = new Vec3(
                desired.x,
                clamp(desired.y, -PLAYER_SWIM_VERTICAL_SPEED, PLAYER_SWIM_VERTICAL_SPEED),
                desired.z
        );

        Vec3 next = current.add(desired.subtract(current).scale(STEERING_ACCELERATION));
        return capVelocity(next);
    }

    /**
     * Applies neutral water control without an artificial constant upward
     * command. Existing drift is damped on each tick. PACBehaviorController
     * separately chooses a visible shore or surface target while submerged;
     * vanilla water physics remains responsible for fluid drag and collisions.
     */
    public static Vec3 idle(Vec3 currentVelocity) {
        Vec3 current = finiteOrZero(currentVelocity);
        return capVelocity(new Vec3(
                current.x * IDLE_HORIZONTAL_DAMPING,
                current.y * IDLE_VERTICAL_DAMPING,
                current.z * IDLE_HORIZONTAL_DAMPING
        ));
    }

    private static Vec3 capVelocity(Vec3 velocity) {
        Vec3 horizontalCapped = capHorizontal(velocity, PLAYER_SWIM_HORIZONTAL_SPEED);
        return new Vec3(
                horizontalCapped.x,
                clamp(horizontalCapped.y, -PLAYER_SWIM_VERTICAL_SPEED, PLAYER_SWIM_VERTICAL_SPEED),
                horizontalCapped.z
        );
    }

    private static Vec3 capHorizontal(Vec3 velocity, double maximum) {
        double horizontal = Math.sqrt(velocity.x * velocity.x + velocity.z * velocity.z);
        if (!Double.isFinite(horizontal) || horizontal <= maximum || horizontal < 1.0E-9D) {
            return velocity;
        }
        double scale = maximum / horizontal;
        return new Vec3(velocity.x * scale, velocity.y, velocity.z * scale);
    }

    private static Vec3 finiteOrZero(Vec3 value) {
        return isFinite(value) ? value : Vec3.ZERO;
    }

    private static boolean isFinite(Vec3 value) {
        return value != null && Double.isFinite(value.x)
                && Double.isFinite(value.y) && Double.isFinite(value.z);
    }

    private static double clamp(double value, double minimum, double maximum) {
        return Math.max(minimum, Math.min(maximum, value));
    }
}
