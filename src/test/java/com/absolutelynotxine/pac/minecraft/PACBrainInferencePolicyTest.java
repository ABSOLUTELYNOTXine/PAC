package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACBrainInferencePolicyTest {
    @Test
    void schedulesOnlyLoadedLivingIdleServerSubjects() {
        assertTrue(PACBrainInferencePolicy.shouldSubmit(true, true, true, false));
        assertFalse(PACBrainInferencePolicy.shouldSubmit(false, true, true, false));
        assertFalse(PACBrainInferencePolicy.shouldSubmit(true, false, true, false));
        assertFalse(PACBrainInferencePolicy.shouldSubmit(true, true, false, false));
        assertFalse(PACBrainInferencePolicy.shouldSubmit(true, true, true, true));
    }
}
