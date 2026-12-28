package com.absolutelynotxine.pac.minecraft;

/** Pure gate for learning recipes from observed player crafting events. */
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
