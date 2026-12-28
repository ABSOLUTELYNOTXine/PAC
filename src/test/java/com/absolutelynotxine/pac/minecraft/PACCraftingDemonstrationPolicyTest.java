package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACCraftingDemonstrationPolicyTest {
    @Test
    void acceptsAVisibleValidRecipeThatTheSubjectHasNotLearned() {
        assertTrue(PACCraftingDemonstrationPolicy.shouldLearn(
                true, true, true, true, false
        ));
    }

    @Test
    void rejectsCraftingThatTheSubjectCouldNotObserve() {
        assertFalse(PACCraftingDemonstrationPolicy.shouldLearn(
                true, false, true, true, false
        ));
    }

    @Test
    void rejectsDemonstrationsForDeadSubjectsOrUnsupportedRecipeSizes() {
        assertFalse(PACCraftingDemonstrationPolicy.shouldLearn(
                false, true, true, true, false
        ));
        assertFalse(PACCraftingDemonstrationPolicy.shouldLearn(
                true, true, false, true, false
        ));
    }

    @Test
    void rejectsEmptyResultsAndPreviouslyKnownRecipes() {
        assertFalse(PACCraftingDemonstrationPolicy.shouldLearn(
                true, true, true, false, false
        ));
        assertFalse(PACCraftingDemonstrationPolicy.shouldLearn(
                true, true, true, true, true
        ));
    }
}
