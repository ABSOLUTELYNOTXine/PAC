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

    @Test
    void unexecutedLanguageProposalBecomesItsOwnRevisitableGoal() {
        UUID subjectId = UUID.randomUUID();
        UUID speakerId = UUID.randomUUID();
        PACReasoningCore core = new PACReasoningCore(subjectId);
        core.observe(new Experience(50L, Experience.Kind.REFLECTION,
                "unimplemented_intent_proposal:move closer to the river", speakerId,
                java.util.Map.of(
                        "personal_relevance", 0.75D,
                        "novelty", 0.85D,
                        "proposal_only", 1.0D,
                        "executed", 0.0D
                )));

        PACReasoningCore.GoalSnapshot proposal = core.snapshot().activeGoals().stream()
                .filter(goal -> goal.kind() == PACReasoningCore.GoalKind.CONSIDER_PROPOSED_INTENTION)
                .findFirst().orElseThrow();

        assertEquals("move closer to the river", proposal.target());
        assertEquals(PACReasoningCore.GoalStatus.ACTIVE, proposal.status());
        assertTrue(proposal.rationale().contains("not been adopted, attempted, or executed"));
        assertEquals(1, core.snapshot().activeGoalCount());
        assertTrue(core.snapshot().reasoningTrace().stream()
                .anyMatch(step -> step.type().equals("intention_proposal")
                        && step.content().contains("No motor action was executed")));
    }

    @Test
    void onlyExplicitProposalOnlyUnexecutedReflectionsBecomeIntentionGoals() {
        PACReasoningCore core = new PACReasoningCore(UUID.randomUUID());
        core.observe(new Experience(1L, Experience.Kind.REFLECTION,
                "unimplemented_intent_proposal:craft an oak boat", null,
                java.util.Map.of("proposal_only", 1.0D, "executed", 1.0D, "novelty", 0.9D)));
        core.observe(new Experience(2L, Experience.Kind.REFLECTION,
                "unimplemented_intent_proposal:warn Flint about the cave", null,
                java.util.Map.of("executed", 0.0D, "novelty", 0.9D)));

        assertTrue(core.snapshot().activeGoals().stream()
                .noneMatch(goal -> goal.kind()
                        == PACReasoningCore.GoalKind.CONSIDER_PROPOSED_INTENTION));
    }

    @Test
    void adoptedIntentionRemainsAnOpenPersonalGoalAcrossNbtRoundTrip() {
        UUID subjectId = UUID.randomUUID();
        PACReasoningCore core = new PACReasoningCore(subjectId);
        core.considerProposedIntention("warn Flint about the cave",
                UUID.randomUUID(), 0.75D, 10L);

        assertTrue(core.adoptProposedIntention(
                "warn Flint about the cave", "The subject independently chose to keep this goal.", 20L));

        PACReasoningCore restored = PACReasoningCore.load(core.save(), subjectId);
        PACReasoningCore.GoalSnapshot adopted = restored.snapshot().activeGoals().stream()
                .filter(goal -> goal.kind() == PACReasoningCore.GoalKind.CONSIDER_PROPOSED_INTENTION)
                .findFirst().orElseThrow();

        assertEquals(PACReasoningCore.GoalStatus.ADOPTED, adopted.status());
        assertTrue(adopted.rationale().contains("does not mean the intention has been attempted or executed"));
        assertTrue(adopted.outcome().contains("no action execution is implied"));
        assertTrue(restored.completeGoal(adopted.id(), "The subject later reports the goal is complete.", 40L));
        assertTrue(restored.snapshot().activeGoals().stream()
                .noneMatch(goal -> goal.id().equals(adopted.id())));
    }

    @Test
    void revisingAnIntentionRetainsTheOldProposalAsAbandonedHistory() {
        UUID subjectId = UUID.randomUUID();
        PACReasoningCore core = new PACReasoningCore(subjectId);
        core.considerProposedIntention("move closer to the river",
                UUID.randomUUID(), 0.7D, 10L);

        PACReasoningCore.GoalSnapshot revised = core.reviseProposedIntention(
                "move closer to the river",
                "watch the river from higher ground",
                UUID.randomUUID(),
                "The first wording was too broad; a safer vantage is preferred.",
                20L
        );

        assertEquals("watch the river from higher ground", revised.target());
        assertEquals(PACReasoningCore.GoalStatus.ACTIVE, revised.status());

        net.minecraft.nbt.ListTag savedGoals = core.save().getList("goals", net.minecraft.nbt.Tag.TAG_COMPOUND);
        boolean oldProposalAbandoned = false;
        for (int index = 0; index < savedGoals.size(); index++) {
            net.minecraft.nbt.CompoundTag item = savedGoals.getCompound(index);
            if (item.getString("target").equals("move closer to the river")) {
                oldProposalAbandoned = item.getString("status").equals("ABANDONED");
            }
        }
        assertTrue(oldProposalAbandoned);
    }

    @Test
    void abandonedIntentionCanBeRejectedWithoutDeletingItsHistory() {
        PACReasoningCore core = new PACReasoningCore(UUID.randomUUID());
        core.considerProposedIntention("retreat toward the others", null, 0.6D, 5L);

        assertTrue(core.abandonProposedIntention(
                "retreat toward the others", "The subject chose to remain here instead.", 15L));
        assertFalse(core.abandonProposedIntention(
                "retreat toward the others", "A duplicate review must not rewrite history.", 16L));

        net.minecraft.nbt.ListTag savedGoals = core.save().getList("goals", net.minecraft.nbt.Tag.TAG_COMPOUND);
        assertEquals(1, savedGoals.size());
        assertEquals("ABANDONED", savedGoals.getCompound(0).getString("status"));
    }

    @Test
    void longIntentProposalCanStillBeAdoptedAfterTargetPersistenceLimit() {
        PACReasoningCore core = new PACReasoningCore(UUID.randomUUID());
        String longIntent = "consider " + "a".repeat(245);

        PACReasoningCore.GoalSnapshot proposal = core.considerProposedIntention(
                longIntent, UUID.randomUUID(), 0.7D, 10L
        );

        assertEquals(240, proposal.target().length());
        assertTrue(core.adoptProposedIntention(
                longIntent, "The subject chose to keep the proposal.", 20L
        ));
        assertEquals(PACReasoningCore.GoalStatus.ADOPTED,
                core.snapshot().activeGoals().get(0).status());
    }

    @Test
    void adoptedIntentionsOutliveCompletedAndAbandonedGoalHistoryAtCapacity() {
        PACReasoningCore core = new PACReasoningCore(UUID.randomUUID());
        core.considerProposedIntention("old abandoned proposal", null, 0.1D, 1L);
        assertTrue(core.abandonProposedIntention(
                "old abandoned proposal", "The subject rejected it.", 2L));

        core.considerProposedIntention("long-term adopted intention", null, 0.1D, 3L);
        assertTrue(core.adoptProposedIntention(
                "long-term adopted intention", "The subject chose to keep this goal.", 4L));

        for (int index = 0; index < PACReasoningCore.MAX_GOALS + 4; index++) {
            core.considerProposedIntention(
                    "new consideration " + index, null, 0.9D, 10L + index);
        }

        assertTrue(core.snapshot().activeGoals().stream()
                .anyMatch(goal -> goal.target().equals("long-term adopted intention")
                        && goal.status() == PACReasoningCore.GoalStatus.ADOPTED));
        assertFalse(core.snapshot().activeGoals().stream()
                .anyMatch(goal -> goal.target().equals("old abandoned proposal")));
        assertTrue(core.snapshot().activeGoalCount() <= PACReasoningCore.MAX_GOALS);
    }

    @Test
    void reviewCanOnlyTargetTheHighestPriorityIntentionVisibleToTheLanguageFaculty() {
        UUID speaker = UUID.randomUUID();
        PACReasoningCore core = new PACReasoningCore(UUID.randomUUID());
        core.considerProposedIntention(
                "warn Flint about the cave", speaker, 0.95D, 1L);
        core.considerProposedIntention(
                "inspect the cave entrance from outside", speaker, 0.60D, 2L);
        core.considerProposedIntention(
                "check the river crossing", speaker, 0.20D, 3L);

        assertTrue(core.languageIntentContext(2).contains(
                "status=CONSIDERED; intention=warn Flint about the cave"));
        assertTrue(core.languageIntentContext(2).contains(
                "status=CONSIDERED; intention=inspect the cave entrance from outside"));
        assertFalse(core.languageIntentContext(2).contains("check the river crossing"));
        assertFalse(core.reviewProposedIntention(
                "check the river crossing",
                PACReasoningCore.IntentionReviewDecision.ADOPT,
                "",
                speaker,
                3L
        ));

        assertTrue(core.reviewProposedIntention(
                "warn Flint about the cave",
                PACReasoningCore.IntentionReviewDecision.ABANDON,
                "",
                speaker,
                4L
        ));
        assertTrue(core.languageIntentContext(2).contains(
                "status=CONSIDERED; intention=inspect the cave entrance from outside"));
        assertTrue(core.languageIntentContext(2).contains(
                "status=CONSIDERED; intention=check the river crossing"));
        assertTrue(core.reviewProposedIntention(
                "check the river crossing",
                PACReasoningCore.IntentionReviewDecision.ADOPT,
                "",
                speaker,
                5L
        ));
    }

    @Test
    void intentionContextListsOnlyReviewableConsideredAndAdoptedProposals() {
        PACReasoningCore core = new PACReasoningCore(UUID.randomUUID());
        core.considerProposedIntention("check the river crossing", null, 0.7D, 1L);
        core.considerProposedIntention("warn Flint about the cave", null, 0.8D, 2L);
        core.adoptProposedIntention("warn Flint about the cave", "The subject retained this goal.", 3L);
        core.considerProposedIntention("retreat from the ridge", null, 0.6D, 4L);
        core.abandonProposedIntention("retreat from the ridge", "The subject chose another route.", 5L);

        String context = core.languageIntentContext(4);

        assertTrue(context.contains("status=CONSIDERED; intention=check the river crossing"));
        assertTrue(context.contains("status=ADOPTED; intention=warn Flint about the cave"));
        assertFalse(context.contains("retreat from the ridge"));
        assertFalse(context.contains("UNDERSTAND_NOVEL_EXPERIENCE"));
    }

    @Test
    void explicitIntentionReviewCanAdoptAbandonAndReviseOnlyOpenOwnedProposals() {
        UUID contextSubject = UUID.randomUUID();
        PACReasoningCore core = new PACReasoningCore(UUID.randomUUID());
        core.considerProposedIntention("warn Flint about the cave", contextSubject, 0.7D, 1L);
        core.considerProposedIntention("check the river crossing", contextSubject, 0.6D, 2L);
        core.considerProposedIntention("move closer to the ridge", contextSubject, 0.5D, 3L);

        assertTrue(core.reviewProposedIntention(
                "warn Flint about the cave",
                PACReasoningCore.IntentionReviewDecision.ADOPT,
                "",
                contextSubject,
                4L
        ));
        assertEquals(PACReasoningCore.GoalStatus.ADOPTED,
                core.languageIntentContext(4).contains("status=ADOPTED; intention=warn Flint about the cave")
                        ? PACReasoningCore.GoalStatus.ADOPTED : PACReasoningCore.GoalStatus.ACTIVE);
        assertFalse(core.reviewProposedIntention(
                "warn Flint about the cave",
                PACReasoningCore.IntentionReviewDecision.ADOPT,
                "",
                contextSubject,
                5L
        ));
        assertTrue(core.reviewProposedIntention(
                "warn Flint about the cave",
                PACReasoningCore.IntentionReviewDecision.ABANDON,
                "",
                contextSubject,
                6L
        ));
        assertFalse(core.languageIntentContext(4).contains("warn Flint about the cave"));

        assertTrue(core.reviewProposedIntention(
                "check the river crossing",
                PACReasoningCore.IntentionReviewDecision.ABANDON,
                "",
                contextSubject,
                7L
        ));
        assertFalse(core.languageIntentContext(4).contains("check the river crossing"));

        assertTrue(core.reviewProposedIntention(
                "move closer to the ridge",
                PACReasoningCore.IntentionReviewDecision.REVISE,
                "watch the ridge from higher ground",
                contextSubject,
                8L
        ));
        assertFalse(core.languageIntentContext(4).contains("move closer to the ridge"));
        assertTrue(core.languageIntentContext(4).contains(
                "status=CONSIDERED; intention=watch the ridge from higher ground"));

        assertFalse(core.reviewProposedIntention(
                "unknown intention not owned by this subject",
                PACReasoningCore.IntentionReviewDecision.ADOPT,
                "",
                contextSubject,
                9L
        ));
    }

    @Test
    void privateDeliberationCanProposeANewPersonalGoalWhenNoIntentionsExist() {
        UUID subjectId = UUID.randomUUID();
        PACReasoningCore core = new PACReasoningCore(subjectId);
        assertFalse(core.hasReviewableIntentions());

        assertTrue(core.reviewProposedIntention(
                "",
                PACReasoningCore.IntentionReviewDecision.PROPOSE,
                "check the slope for oak logs",
                null,
                100L
        ));

        PACReasoningCore.GoalSnapshot proposal = core.snapshot().activeGoals().stream()
                .filter(goal -> goal.kind()
                        == PACReasoningCore.GoalKind.CONSIDER_PROPOSED_INTENTION)
                .findFirst().orElseThrow();
        assertEquals("check the slope for oak logs", proposal.target());
        assertEquals(PACReasoningCore.GoalStatus.ACTIVE, proposal.status());
        assertTrue(proposal.rationale().contains("private reflection"));
        assertTrue(proposal.rationale().contains("not been adopted, attempted, or executed"));
        assertTrue(core.hasReviewableIntentions());
        assertTrue(core.snapshot().recentReflections().stream()
                .anyMatch(reflection -> reflection.action().equals("intention_self_proposed")
                        && reflection.summary().contains("not been attempted or executed")));
        assertTrue(core.snapshot().reasoningTrace().stream()
                .anyMatch(step -> step.type().equals("intention_self_proposed")));
    }

    @Test
    void privateDeliberationCanKeepAtMostTwoOpenSelfProposedIntentions() {
        PACReasoningCore core = new PACReasoningCore(UUID.randomUUID());

        assertTrue(core.reviewProposedIntention(
                "", PACReasoningCore.IntentionReviewDecision.PROPOSE,
                "check the slope for oak logs", null, 1L));
        assertTrue(core.reviewProposedIntention(
                "", PACReasoningCore.IntentionReviewDecision.PROPOSE,
                "ask Flint whether the cave report was firsthand", null, 2L));
        assertFalse(core.reviewProposedIntention(
                "", PACReasoningCore.IntentionReviewDecision.PROPOSE,
                "compare the eastern trail with the river crossing", null, 3L));
        assertEquals(2, core.snapshot().activeGoals().stream()
                .filter(goal -> goal.kind()
                        == PACReasoningCore.GoalKind.CONSIDER_PROPOSED_INTENTION)
                .count());

        assertTrue(core.abandonProposedIntention(
                "check the slope for oak logs", "The subject chose another priority.", 4L));
        assertTrue(core.reviewProposedIntention(
                "", PACReasoningCore.IntentionReviewDecision.PROPOSE,
                "compare the eastern trail with the river crossing", null, 5L));
        assertEquals(2, core.snapshot().activeGoals().stream()
                .filter(goal -> goal.kind()
                        == PACReasoningCore.GoalKind.CONSIDER_PROPOSED_INTENTION)
                .count());
    }

    @Test
    void privateProposalRejectsSocialContextBlankTextAndDuplicateOpenIntentions() {
        PACReasoningCore core = new PACReasoningCore(UUID.randomUUID());
        UUID speaker = UUID.randomUUID();

        assertFalse(core.reviewProposedIntention(
                "", PACReasoningCore.IntentionReviewDecision.PROPOSE,
                "ask Flint whether the cave report was firsthand", speaker, 1L));
        assertFalse(core.reviewProposedIntention(
                "", PACReasoningCore.IntentionReviewDecision.PROPOSE,
                "", null, 2L));
        assertTrue(core.reviewProposedIntention(
                "", PACReasoningCore.IntentionReviewDecision.PROPOSE,
                "ask Flint whether the cave report was firsthand", null, 3L));
        assertFalse(core.reviewProposedIntention(
                "", PACReasoningCore.IntentionReviewDecision.PROPOSE,
                "ask Flint whether the cave report was firsthand", null, 4L));
        assertEquals(1, core.snapshot().activeGoalCount());
    }

    @Test
    void reportsReviewableIntentionsOnlyWhileConsideredOrAdoptedGoalsRemainOpen() {
        PACReasoningCore core = new PACReasoningCore(UUID.randomUUID());
        assertFalse(core.hasReviewableIntentions());

        core.considerProposedIntention("keep watch near the river crossing", null, 0.7D, 1L);
        assertTrue(core.hasReviewableIntentions());

        assertTrue(core.adoptProposedIntention(
                "keep watch near the river crossing", "The subject chose this goal.", 2L));
        assertTrue(core.hasReviewableIntentions());

        assertTrue(core.abandonProposedIntention(
                "keep watch near the river crossing", "The subject no longer needs this goal.", 3L));
        assertFalse(core.hasReviewableIntentions());
    }
}
