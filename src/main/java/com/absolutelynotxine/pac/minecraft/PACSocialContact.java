package com.absolutelynotxine.pac.minecraft;

/** Shared rules for a deliberate face-to-face conversational contact. */
public final class PACSocialContact {
    public static final double MAX_DISTANCE = 4.5D;
    public static final double MAX_DISTANCE_SQUARED = MAX_DISTANCE * MAX_DISTANCE;
    public static final double MIN_FACING_DOT = 0.50D;

    private PACSocialContact() {
    }

    /**
     * Creative and spectator players remain perceptible, but are excluded from
     * social approach, incoming chat and face-to-face conversation.
     */
    public static boolean isEligibleConversationPlayer(
            boolean sameLevel, boolean alive, boolean spectator, boolean creative
    ) {
        return sameLevel && alive && !spectator && !creative;
    }

    public static boolean inRange(double distanceSquared) {
        return Double.isFinite(distanceSquared) && distanceSquared >= 0.0D
                && distanceSquared <= MAX_DISTANCE_SQUARED;
    }

    public static boolean isFacing(double facingDot) {
        return Double.isFinite(facingDot) && facingDot >= MIN_FACING_DOT;
    }

    public static boolean canSpeak(double distanceSquared, double facingDot, boolean clearLineOfSight) {
        return clearLineOfSight && inRange(distanceSquared) && isFacing(facingDot);
    }
}
