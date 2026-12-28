package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACBrainInferencePolicyTest {
    @Test
    void discardsInferenceResultsForDeadMovedOrReplacedSubjects() {
        assertTrue(PACBrainInferencePolicy.shouldCommit(true, true, true));
        assertFalse(PACBrainInferencePolicy.shouldCommit(false, true, true));
        assertFalse(PACBrainInferencePolicy.shouldCommit(true, false, true));
        assertFalse(PACBrainInferencePolicy.shouldCommit(true, true, false));
    }

    @Test
    void schedulesOnlyLoadedLivingIdleServerSubjects() {
        assertTrue(PACBrainInferencePolicy.shouldSubmit(true, true, true, false));
        assertFalse(PACBrainInferencePolicy.shouldSubmit(false, true, true, false));
        assertFalse(PACBrainInferencePolicy.shouldSubmit(true, false, true, false));
        assertFalse(PACBrainInferencePolicy.shouldSubmit(true, true, false, false));
        assertFalse(PACBrainInferencePolicy.shouldSubmit(true, true, true, true));
    }
}
