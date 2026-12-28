package com.absolutelynotxine.pac.core;

import net.minecraft.nbt.CompoundTag;
import org.junit.jupiter.api.Test;

import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

final class PACReasoningCoreTest {
    @Test
    void directEvidenceRetainsProvenanceAndContradictions() {
        PACReasoningCore core = new PACReasoningCore(UUID.randomUUID());
        PACReasoningCore.BeliefSnapshot supported = core.recordWorldRelation(
                "surface:12", "has_material", "sand", true, 0.95D, "direct_visual_ray", 100L);
        assertTrue(supported.probability() > 0.5D);
        assertTrue(supported.provenance().contains("direct_visual_ray"));

        PACReasoningCore.BeliefSnapshot contradicted = core.recordWorldRelation(
                "surface:12", "has_material", "sand", false, 0.95D, "later_visual_ray", 120L);
        assertTrue(contradicted.contradicted());
        assertEquals(1, contradicted.supportingEvidence());
        assertEquals(1, contradicted.refutingEvidence());
        assertTrue(core.snapshot().activeGoals().stream()
                .anyMatch(goal -> goal.kind() == PACReasoningCore.GoalKind.RESOLVE_CONTRADICTION));
        assertTrue(core.snapshot().hypotheses().size() >= 2);
    }

    @Test
    void deductiveTransitivityUsesOnlyExplicitObservedPremises() {
        PACReasoningCore core = new PACReasoningCore(UUID.randomUUID());
        core.recordWorldRelation("oak", "is_a", "tree", true, 0.90D, "field_observation", 10L);
        core.recordWorldRelation("tree", "is_a", "plant", true, 0.88D, "field_observation", 11L);
        core.reasonNow(20L);

        PACReasoningCore.BeliefSnapshot inferred = core.belief("oak", "is_a", "plant");
        assertNotNull(inferred);
        assertTrue(inferred.probability() > 0.5D);
        assertTrue(inferred.inferredEvidence() > 0);
        assertTrue(inferred.provenance().contains("deduction:transitivity"));
    }

    @Test
    void predictionErrorCreatesReflectionCompetingHypothesesAndGoal() {
        PACReasoningCore core = new PACReasoningCore(UUID.randomUUID());
        core.observe(new Experience(240L, Experience.Kind.ACTION_OUTCOME,
                "intervention:walk_to:stone_corridor", null,
                java.util.Map.of("predicted_effect", 0.85D, "observed_effect", -0.45D,
                        "absolute_prediction_error", 1.0D, "model_confidence", 0.55D)));

        PACReasoningCore.ReasoningSnapshot snapshot = core.snapshot();
        assertEquals(1, snapshot.selfModel().capabilities().get("walk_to").trials());
        assertEquals(1, snapshot.reflectionCount());
        assertTrue(snapshot.hypotheses().stream()
                .anyMatch(value -> value.target().equals("walk_to@stone_corridor")));
        assertTrue(snapshot.activeGoals().stream()
                .anyMatch(goal -> goal.kind() == PACReasoningCore.GoalKind.EXPLAIN_SURPRISE));
    }

    @Test
    void hypothesesChangeOnlyAfterEvidenceIsEvaluated() {
        PACReasoningCore core = new PACReasoningCore(UUID.randomUUID());
        String id = core.proposeHypothesis("wood", "Wood may float in water.",
                "A candidate explanation that has not yet been tested.",
                0.50D, java.util.List.of("observation-1"), 1L);
        assertEquals(PACReasoningCore.HypothesisStatus.PROPOSED,
                core.snapshot().hypotheses().get(0).status());

        core.evaluateHypothesis(id, true, 0.9D, "controlled_trial_1", 2L);
        core.evaluateHypothesis(id, true, 0.9D, "controlled_trial_2", 3L);
        PACReasoningCore.HypothesisSnapshot result =
                core.evaluateHypothesis(id, true, 0.9D, "controlled_trial_3", 4L);
        assertEquals(PACReasoningCore.HypothesisStatus.SUPPORTED, result.status());
        assertTrue(result.posteriorConfidence() >= 0.75D);
    }

    @Test
    void nbtRoundTripPreservesIndividualCognitiveState() {
        UUID id = UUID.randomUUID();
        PACReasoningCore original = new PACReasoningCore(id);
        original.recordWorldRelation("oak", "is_a", "tree", true, 0.9D, "direct_observation", 10L);
        original.recordWorldRelation("tree", "is_a", "plant", true, 0.9D, "direct_observation", 11L);
        original.reasonNow(20L);
        original.observe(new Experience(30L, Experience.Kind.ACTION_OUTCOME,
                "intervention:walk_to:rough_ground", null,
                java.util.Map.of("predicted_effect", 0.7D, "observed_effect", 0.2D,
                        "absolute_prediction_error", 0.5D)));

        CompoundTag saved = original.save();
        PACReasoningCore restored = PACReasoningCore.load(saved, id);
        PACReasoningCore.ReasoningSnapshot before = original.snapshot();
        PACReasoningCore.ReasoningSnapshot after = restored.snapshot();

        assertEquals(id, restored.subjectId());
        assertEquals(before.beliefCount(), after.beliefCount());
        assertEquals(before.hypothesisCount(), after.hypothesisCount());
        assertEquals(before.activeGoalCount(), after.activeGoalCount());
        assertEquals(before.selfModel().totalActionTrials(), after.selfModel().totalActionTrials());
        assertEquals(before.reflectionCount(), after.reflectionCount());
    }

    @Test
    void legacySurfaceWorldRelationsAndBeliefsMigrateToTheRestoredDimension() {
        UUID subjectId = UUID.randomUUID();
        PACReasoningCore original = new PACReasoningCore(subjectId);
        original.recordWorldRelation(
                "surface:123456789", "has_material", "minecraft:grass_block",
                true, 0.92D, "direct_visual_ray", 42L);
        CompoundTag saved = original.save();

        PACReasoningCore restored = PACReasoningCore.load(
                saved, subjectId, "minecraft:the_nether");

        assertNotNull(restored.belief(
                "surface:minecraft:the_nether|123456789",
                "has_material", "minecraft:grass_block"));
        assertNull(restored.belief(
                "surface:123456789",
                "has_material", "minecraft:grass_block"));
    }

    @Test
    void migratedLegacyEvidenceMergesWithExistingDimensionQualifiedEvidence() {
        UUID subjectId = UUID.randomUUID();
        PACReasoningCore original = new PACReasoningCore(subjectId);
        original.recordWorldRelation(
                "surface:123456789", "has_material", "minecraft:grass_block",
                true, 0.80D, "legacy_visual_ray", 42L);
        original.recordWorldRelation(
                "surface:minecraft:the_nether|123456789", "has_material", "minecraft:grass_block",
                true, 0.95D, "dimension_visual_ray", 43L);
        CompoundTag saved = original.save();

        PACReasoningCore restored = PACReasoningCore.load(
                saved, subjectId, "minecraft:the_nether");
        PACReasoningCore.BeliefSnapshot belief = restored.belief(
                "surface:minecraft:the_nether|123456789",
                "has_material", "minecraft:grass_block");

        assertNotNull(belief);
        assertEquals(2, belief.supportingEvidence());
        assertTrue(belief.confidence() >= 0.95D);
    }

    @Test
    void alreadyDimensionQualifiedSurfaceFactsAreNotRewritten() {
        UUID subjectId = UUID.randomUUID();
        PACReasoningCore original = new PACReasoningCore(subjectId);
        original.recordWorldRelation(
                "surface:minecraft:overworld|123456789", "has_material", "minecraft:stone",
                true, 0.91D, "direct_visual_ray", 43L);
        CompoundTag saved = original.save();

        PACReasoningCore restored = PACReasoningCore.load(
                saved, subjectId, "minecraft:the_nether");

        assertNotNull(restored.belief(
                "surface:minecraft:overworld|123456789",
                "has_material", "minecraft:stone"));
        assertNull(restored.belief(
                "surface:minecraft:the_nether|123456789",
                "has_material", "minecraft:stone"));
    }

    @Test
    void duplicateEvidenceIsIdempotentAndStateRemainsBounded() {
        PACReasoningCore core = new PACReasoningCore(UUID.randomUUID());
        core.recordWorldRelation("a", "is_a", "b", true, 0.9D, "same_sensor", 1L);
        double first = core.belief("a", "is_a", "b").probability();
        core.recordWorldRelation("a", "is_a", "b", true, 0.9D, "same_sensor", 1L);
        assertEquals(first, core.belief("a", "is_a", "b").probability(), 1.0E-9D);

        for (int index = 0; index < PACReasoningCore.MAX_BELIEFS + 20; index++) {
            core.recordWorldRelation("subject-" + index, "observed", "object-" + index,
                    true, 0.8D, "bounded_test", index + 2L);
        }
        assertTrue(core.snapshot().beliefCount() <= PACReasoningCore.MAX_BELIEFS);
        assertTrue(core.snapshot().worldRelationCount() <= PACReasoningCore.MAX_WORLD_RELATIONS);
    }

    @Test
    void repeatedSurfaceObservationsShareOneSemanticNoveltyGoal() {
        PACReasoningCore core = new PACReasoningCore(UUID.randomUUID());
        core.observe(new Experience(1L, Experience.Kind.PERCEPTION,
                "visible_surface:sand@1,64,1", null, java.util.Map.of("novelty", 0.85D)));
        core.observe(new Experience(2L, Experience.Kind.PERCEPTION,
                "visible_surface:sand@18,64,27", null, java.util.Map.of("novelty", 0.85D)));

        long matchingGoals = core.snapshot().activeGoals().stream()
                .filter(goal -> goal.kind() == PACReasoningCore.GoalKind.UNDERSTAND_NOVEL_EXPERIENCE)
                .filter(goal -> goal.target().equals("PERCEPTION:visible_surface:sand"))
                .count();
        assertEquals(1L, matchingGoals);
    }

    @Test
    void cognitiveGoalsAreNotMotorCommands() {
        PACReasoningCore core = new PACReasoningCore(UUID.randomUUID());
        core.observe(new Experience(5L, Experience.Kind.DISCOVERY,
                "learned_relation:wood_is_a_material", null,
                java.util.Map.of("novelty", 0.9D, "reliability", 0.8D)));
        assertTrue(core.snapshot().activeGoals().stream()
                .anyMatch(goal -> goal.kind() == PACReasoningCore.GoalKind.UNDERSTAND_NOVEL_EXPERIENCE));
        assertTrue(core.snapshot().activeGoals().stream()
                .noneMatch(goal -> goal.target().startsWith("move_to:")
                        || goal.target().startsWith("attack:")
                        || goal.target().startsWith("jump:")));
    }
}
