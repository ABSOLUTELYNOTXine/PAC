package com.absolutelynotxine.pac.core;

import org.junit.jupiter.api.Test;

import java.util.Map;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

final class PACMindReasoningPersistenceTest {
    @Test
    void selfModelUsesActionEffectRelativeToNoActionControl() {
        PACMind mind = new PACMind(UUID.randomUUID());
        mind.observeControlOutcome("stone_corridor", 0.35D, 100L);
        mind.observeActionOutcome("walk_to", "stone_corridor", 0.15D, 0.55D, 110L);

        PACReasoningCore.SelfModelSnapshot self = mind.reasoningCore().selfModel();
        PACReasoningCore.CapabilitySnapshot walking = self.capabilities().get("walk_to");

        assertNotNull(walking);
        assertEquals(0.20D, walking.meanObservedEffect(), 1.0E-9D);
        assertEquals(1, walking.trials());
        assertEquals(1, self.totalActionTrials());
        assertFalse(self.capabilities().containsKey("no_action_control"));
    }

    @Test
    void mindSaveAndLoadPreservesItsPrivateReasoningState() {
        UUID subjectId = UUID.randomUUID();
        PACMind original = new PACMind(subjectId);
        original.experience(new Experience(10L, Experience.Kind.DISCOVERY,
                "learned crafting recipe: planks", null,
                Map.of("novelty", 0.9D, "reliability", 0.9D)));
        original.recordWorldRelation("surface:42", "has_material", "stone",
                true, 0.94D, "direct_visual_ray", 11L);
        original.advance(0.05D, 12L);

        PACMind restored = PACMind.load(original.save());
        PACReasoningCore.ReasoningSnapshot snapshot = restored.reasoningCore().snapshot();

        assertEquals(subjectId, restored.subjectId());
        assertEquals(2, snapshot.beliefCount());
        assertTrue(snapshot.activeGoalCount() > 0);
        assertEquals(0, snapshot.selfModel().totalActionTrials());
    }

    @Test
    void privateIntentionReviewCadencePersistsAcrossMindReloads() {
        UUID subjectId = UUID.randomUUID();
        PACMind original = new PACMind(subjectId);
        original.experience(new Experience(
                10L,
                Experience.Kind.REFLECTION,
                "unimplemented_intent_proposal:warn Flint about the cave",
                UUID.randomUUID(),
                Map.of("proposal_only", 1.0D, "executed", 0.0D)
        ));

        PACMind emptyMind = new PACMind(UUID.randomUUID());
        assertTrue(emptyMind.tryBeginInternalIntentionReview(100L, 600L));
        assertEquals(100L, emptyMind.lastInternalIntentionReviewTick());
        assertTrue(original.tryBeginInternalIntentionReview(100L, 600L));
        assertFalse(original.tryBeginInternalIntentionReview(699L, 600L));
        assertEquals(100L, original.lastInternalIntentionReviewTick());

        PACMind restored = PACMind.load(original.save());
        assertEquals(100L, restored.lastInternalIntentionReviewTick());
        assertFalse(restored.tryBeginInternalIntentionReview(699L, 600L));
        assertTrue(restored.tryBeginInternalIntentionReview(700L, 600L));
        assertEquals(700L, restored.lastInternalIntentionReviewTick());

        assertTrue(restored.reasoningCore().abandonProposedIntention(
                "warn Flint about the cave", "The subject no longer considers this necessary.", 710L));
        assertFalse(restored.tryBeginInternalIntentionReview(1_300L, 600L));
    }
}
