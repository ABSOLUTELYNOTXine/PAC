package com.absolutelynotxine.pac.minecraft;

/** Pure decision policy for intercepting a subject's first lethal hit. */
public final class PACDeathTransferPolicy {
    private PACDeathTransferPolicy() {
    }

    public static boolean shouldTransfer(boolean pacSubject,
                                         boolean alreadyTerminal,
                                         boolean transferPreviouslyFailed,
                                         boolean inLimbo,
                                         float currentHealth,
                                         float mitigatedDamage) {
        return pacSubject
                && !alreadyTerminal
                && !transferPreviouslyFailed
                && !inLimbo
                && Float.isFinite(currentHealth)
                && currentHealth > 0.0F
                && Float.isFinite(mitigatedDamage)
                && mitigatedDamage >= currentHealth;
    }
}
