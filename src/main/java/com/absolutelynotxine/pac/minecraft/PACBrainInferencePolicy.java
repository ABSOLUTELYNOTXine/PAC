package com.absolutelynotxine.pac.minecraft;

/** Pure eligibility rule for scheduling one per-subject recurrent step. */
public final class PACBrainInferencePolicy {
    private PACBrainInferencePolicy() {
    }

    public static boolean shouldSubmit(
            boolean modelLoaded,
            boolean serverThread,
            boolean subjectAlive,
            boolean subjectInFlight
    ) {
        return modelLoaded && serverThread && subjectAlive && !subjectInFlight;
    }

    /** Reject a late result if the entity died, changed dimensions or was replaced. */
    public static boolean shouldCommit(
            boolean subjectAlive,
            boolean sameDimension,
            boolean subjectIdentityMatches
    ) {
        return subjectAlive && sameDimension && subjectIdentityMatches;
    }
}
