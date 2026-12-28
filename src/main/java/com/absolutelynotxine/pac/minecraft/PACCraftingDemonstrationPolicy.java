package com.absolutelynotxine.pac.minecraft;

/** Pure eligibility policy for learning from an observed crafting event. */
final class PACCraftingDemonstrationPolicy {
    private PACCraftingDemonstrationPolicy() {
    }

    static boolean shouldLearn(
            boolean subjectAlive,
            boolean subjectCanSeeCraft,
            boolean recipeFitsTwoByTwo,
            boolean hasCraftedOutput,
            boolean alreadyLearned
    ) {
        return subjectAlive
                && subjectCanSeeCraft
                && recipeFitsTwoByTwo
                && hasCraftedOutput
                && !alreadyLearned;
    }
}
