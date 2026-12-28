package com.absolutelynotxine.pac.core;

/**
 * Slowly changing affective state, not a set of named behaviour modes.
 * These are functional variables for experimentation, not claims that
 * software experiences human feelings.
 */
public record AffectState(double valence, double arousal, double socialBelonging,
                          double griefLoad, double uncertainty) {
    public static AffectState neutral() {
        return new AffectState(0.0, 0.15, 0.5, 0.0, 0.25);
    }

    public AffectState afterSocialLoss(double bond, double familiarity, double sharedHistory) {
        double impact = clamp(0.10 + 0.55 * bond + 0.20 * familiarity + 0.15 * sharedHistory);
        return new AffectState(
                clampSigned(valence - 0.30 * impact),
                clamp(arousal + 0.18 * impact),
                clamp(socialBelonging - 0.35 * impact),
                clamp(griefLoad + 0.70 * impact),
                clamp(uncertainty + 0.08 * impact)
        );
    }

    public AffectState afterSupportiveContact(double quality) {
        double support = clamp(quality);
        return new AffectState(
                clampSigned(valence + 0.10 * support),
                clamp(arousal - 0.05 * support),
                clamp(socialBelonging + 0.16 * support),
                clamp(griefLoad - 0.015 * support),
                uncertainty
        );
    }

    public AffectState afterSocialPresence(double familiarity) {
        double presence = clamp(familiarity);
        return new AffectState(
                clampSigned(valence + 0.025),
                arousal,
                clamp(socialBelonging + 0.06 + 0.04 * presence),
                griefLoad,
                uncertainty
        );
    }

    public AffectState afterReminder(double relevance) {
        double reminder = clamp(relevance);
        return new AffectState(
                clampSigned(valence - 0.10 * reminder),
                clamp(arousal + 0.08 * reminder),
                socialBelonging,
                clamp(griefLoad + 0.10 * reminder),
                uncertainty
        );
    }

    /**
     * Advances latent state in simulation seconds. Grief decays slowly.
     * Social belonging also declines gradually without contact; this creates
     * a pressure signal rather than a scripted "find someone" command.
     */
    public AffectState advance(double elapsedSeconds) {
        if (elapsedSeconds <= 0.0) return this;
        double griefRetention = Math.exp(-Math.log(2.0) * elapsedSeconds / 28_800.0);
        double moodRetention = Math.exp(-Math.log(2.0) * elapsedSeconds / 900.0);
        double arousalRetention = Math.exp(-Math.log(2.0) * elapsedSeconds / 180.0);
        double belongingRetention = Math.exp(-Math.log(2.0) * elapsedSeconds / 21_600.0);
        return new AffectState(
                valence * moodRetention,
                0.15 + (arousal - 0.15) * arousalRetention,
                clamp(socialBelonging * belongingRetention),
                griefLoad * griefRetention,
                0.25 + (uncertainty - 0.25) * moodRetention
        );
    }

    private static double clamp(double value) {
        return Math.max(0.0, Math.min(1.0, value));
    }

    private static double clampSigned(double value) {
        return Math.max(-1.0, Math.min(1.0, value));
    }
}
