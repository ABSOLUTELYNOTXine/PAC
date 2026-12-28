package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACCraftingDemonstrationPolicyTest {
    @Test
    void acceptsAnUnlearnedSupportedRecipeThatTheLivingSubjectCanSee() {
        assertTrue(PACCraftingDemonstrationPolicy.shouldLearn(
                true, true, true, true, false
        ));
    }

    @Test
    void rejectsRecipesOutsideTheSubjectsPerceptionOrCraftingCapability() {
        assertFalse(PACCraftingDemonstrationPolicy.shouldLearn(
                true, false, true, true, false
        ));
        assertFalse(PACCraftingDemonstrationPolicy.shouldLearn(
                true, true, false, true, false
        ));
    }

    @Test
    void rejectsDeadSubjectsEmptyResultsAndDuplicateKnowledge() {
        assertFalse(PACCraftingDemonstrationPolicy.shouldLearn(
                false, true, true, true, false
        ));
        assertFalse(PACCraftingDemonstrationPolicy.shouldLearn(
                true, true, true, false, false
        ));
        assertFalse(PACCraftingDemonstrationPolicy.shouldLearn(
                true, true, true, true, true
        ));
    }
}
