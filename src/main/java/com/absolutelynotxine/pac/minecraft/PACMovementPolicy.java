package com.absolutelynotxine.pac.minecraft;

/**
 * Context-sensitive player locomotion policy.
 *
 * Pace is selected from the urgency of the current, already-perceived task.
 * The actual sprint acceleration is supplied by LivingEntity.setSprinting,
 * which applies Minecraft's native sprint movement-speed modifier.
 */
public final class PACMovementPolicy {
    public static final double PLAYER_WALK_MOVE_MODIFIER = 1.0D;
    // PathfinderMob's MoveControl needs a higher attribute value than Player's
    // input-speed attribute to produce the same world-space walking pace.
    public static final double PLAYER_EQUIVALENT_MOVEMENT_SPEED = 0.23D;

    private static final double SOCIAL_SPRINT_DISTANCE = 10.0D;
    private static final double SOCIAL_TARGET_RADIAL_SPEED = 0.035D;
    private static final double SOCIAL_URGENCY = 0.70D;

    private static final double EXPLORE_SPRINT_DISTANCE = 9.0D;
    private static final double EXPLORE_CURIOSITY = 0.78D;

    private static final double ITEM_SPRINT_DISTANCE = 6.0D;
    private static final int ITEM_SPRINT_REMAINING_TICKS = 180;

    private PACMovementPolicy() {
    }

    /**
     * Sprint only to catch up with a visible player who is actually moving away,
     * and only when the subject has a strong social reason to keep up.
     */
    public static boolean shouldSprintForSocial(double distance,
                                                double targetRadialSpeed,
                                                double socialDrive,
                                                boolean grounded) {
        return grounded
                && distance >= SOCIAL_SPRINT_DISTANCE
                && targetRadialSpeed >= SOCIAL_TARGET_RADIAL_SPEED
                && socialDrive >= SOCIAL_URGENCY;
    }

    /**
     * A highly curious subject may sprint over a long, unobstructed segment
     * that is already inside its visual field.
     */
    public static boolean shouldSprintForExploration(double distance,
                                                     double curiosity,
                                                     boolean grounded) {
        return grounded
                && distance >= EXPLORE_SPRINT_DISTANCE
                && curiosity >= EXPLORE_CURIOSITY;
    }

    /**
     * A nearby item is worth sprinting for only when it is about to despawn.
     * Ordinary collection remains at walking pace.
     */
    public static boolean shouldSprintForItem(double distance,
                                              int itemAge,
                                              int itemLifespan,
                                              boolean grounded) {
        if (!grounded || distance < ITEM_SPRINT_DISTANCE || itemLifespan <= 0) {
            return false;
        }
        int remainingTicks = itemLifespan - itemAge;
        return remainingTicks > 0 && remainingTicks <= ITEM_SPRINT_REMAINING_TICKS;
    }
}
