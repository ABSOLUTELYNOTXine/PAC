package com.absolutelynotxine.pac.core;

import net.minecraft.nbt.CompoundTag;
import org.junit.jupiter.api.Test;

import java.util.Map;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

class PACMindPersistenceTest {
    @Test
    void learnedRecipeKnowledgeSurvivesSaveAndLoadAndIsIndividual() {
        UUID firstId = UUID.randomUUID();
        UUID secondId = UUID.randomUUID();
        PACMind first = new PACMind(firstId);
        PACMind second = new PACMind(secondId);
        String recipeConcept = "learned_crafting_recipe:minecraft:crafting_table|result:minecraft:crafting_table";

        first.experience(new Experience(50L, Experience.Kind.DISCOVERY,
                recipeConcept, null, Map.of("novelty", 0.9D)));

        assertTrue(first.hasExperienceConceptPrefix(
                Experience.Kind.DISCOVERY, "learned_crafting_recipe:minecraft:crafting_table|"));
        assertFalse(second.hasExperienceConceptPrefix(
                Experience.Kind.DISCOVERY, "learned_crafting_recipe:minecraft:crafting_table|"));

        PACMind restored = PACMind.load(first.save());
        assertTrue(restored.hasExperienceConceptPrefix(
                Experience.Kind.DISCOVERY, "learned_crafting_recipe:minecraft:crafting_table|"));
        assertFalse(restored.hasExperienceConceptPrefix(
                Experience.Kind.DISCOVERY, "learned_crafting_recipe:minecraft:stone_pickaxe|"));
    }

    @Test
    void unimplementedIntentProposalsRemainPrivateAndUnexecutedAcrossSaveLoad() {
        UUID subjectId = UUID.randomUUID();
        UUID speakerId = UUID.randomUUID();
        PACMind subject = new PACMind(subjectId);
        String proposalConcept = "unimplemented_intent_proposal:RETREAT";
        subject.experience(new Experience(
                75L,
                Experience.Kind.REFLECTION,
                proposalConcept,
                speakerId,
                Map.of(
                        "personal_relevance", 0.75D,
                        "novelty", 0.85D,
                        "proposal_only", 1.0D,
                        "executed", 0.0D
                )
        ));

        assertTrue(subject.hasExperienceConceptPrefix(
                Experience.Kind.REFLECTION, "unimplemented_intent_proposal:"));
        assertFalse(new PACMind(UUID.randomUUID()).hasExperienceConceptPrefix(
                Experience.Kind.REFLECTION, "unimplemented_intent_proposal:"));

        PACMind restored = PACMind.load(subject.save());
        assertTrue(restored.hasExperienceConceptPrefix(
                Experience.Kind.REFLECTION, "unimplemented_intent_proposal:"));
        Experience proposal = restored.recentExperiences(8).stream()
                .filter(item -> item.concept().equals(proposalConcept))
                .findFirst()
                .orElseThrow();
        assertEquals(1.0D, proposal.evidence("proposal_only", 0.0D), 1.0e-9D);
        assertEquals(0.0D, proposal.evidence("executed", 1.0D), 1.0e-9D);
    }

    @Test
    void saveAndLoadKeepsIdentityMemoryRelationshipsAndAffect() {
        UUID self = UUID.randomUUID();
        UUID companion = UUID.randomUUID();
        PACMind mind = new PACMind(self);
        mind.experience(new Experience(10, Experience.Kind.SOCIAL_INTERACTION,
                "shared_shelter_work", companion,
                Map.of("warmth", 0.95, "reliability", 0.9)));
        mind.experience(new Experience(20, Experience.Kind.SOCIAL_LOSS,
                "companion_absence", companion, Map.of()));

        CompoundTag saved = mind.save();
        PACMind loaded = PACMind.load(saved);
        PACMind.MindSnapshot before = mind.snapshot();
        PACMind.MindSnapshot after = loaded.snapshot();

        assertEquals(self, after.subjectId());
        assertEquals(before.autobiographicalEpisodeCount(), after.autobiographicalEpisodeCount());
        assertEquals(before.knownRelationships(), after.knownRelationships());
        assertEquals(before.livingKnownRelationships(), after.livingKnownRelationships());
        assertEquals(before.affect().griefLoad(), after.affect().griefLoad(), 1.0e-9);
        assertFalse(after.attendedContents().isEmpty());
    }
}
