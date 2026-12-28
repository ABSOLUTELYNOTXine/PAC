package com.absolutelynotxine.pac.core;

import com.absolutelynotxine.pac.communication.SpeechAct;
import com.absolutelynotxine.pac.communication.SpeechMessage;
import net.minecraft.nbt.CompoundTag;
import org.junit.jupiter.api.Test;
import java.util.UUID;
import static org.junit.jupiter.api.Assertions.*;

class PACMindCommunicationTest {
    @Test
    void heardSpeechBecomesPrivateAutobiographicalExperience() {
        UUID subject = UUID.randomUUID();
        UUID speaker = UUID.randomUUID();
        PACMind mind = new PACMind(subject);
        mind.hear(SpeechMessage.create(speaker, "Other subject", subject, SpeechAct.QUESTION,
                "Have you seen the river?", 77L));

        assertEquals(1, mind.snapshot().autobiographicalEpisodeCount());
        Experience remembered = mind.recentExperiences(1).get(0);
        assertEquals(Experience.Kind.COMMUNICATION, remembered.kind());
        assertEquals(speaker, remembered.relatedSubject());
        assertTrue(remembered.concept().contains("Have you seen the river?"));
        assertEquals(1, mind.snapshot().knownRelationships());
        Relationship relationship = mind.relationshipWith(speaker);
        assertEquals(1L, relationship.sharedEpisodes());
        assertTrue(relationship.familiarity() > 0.0D);
        assertTrue(relationship.trust() > 0.0D);
    }

    @Test
    void greetingsProvideSmallSupportiveSignalButWarningsDoNot() {
        UUID subjectId = UUID.randomUUID();
        UUID speakerId = UUID.randomUUID();
        PACMind greeted = new PACMind(subjectId);
        PACMind warned = new PACMind(UUID.randomUUID());

        greeted.hear(SpeechMessage.create(speakerId, "Player", null, SpeechAct.GREETING,
                "Hello", 10L));
        warned.hear(SpeechMessage.create(speakerId, "Player", null, SpeechAct.WARNING,
                "Watch out", 10L));

        assertTrue(greeted.snapshot().affect().socialBelonging() > 0.5D);
        assertEquals(0.5D, warned.snapshot().affect().socialBelonging(), 1.0e-9);
        assertTrue(greeted.relationshipWith(speakerId).bond()
                > warned.relationshipWith(speakerId).bond());
    }

    @Test
    void explanationsReceiveAnExplicitNoveltyWeight() {
        PACMind mind = new PACMind(UUID.randomUUID());
        mind.hear(SpeechMessage.create(
                UUID.randomUUID(), "Player", null, SpeechAct.EXPLANATION,
                "The stream runs behind the ridge.", 11L));

        Experience remembered = mind.recentExperiences(1).get(0);
        assertEquals(0.62D, remembered.evidence("novelty", -1.0D), 1.0e-9D);
    }

    @Test
    void informativeSpeechCreatesAnEpistemicGoalWithoutBecomingAnObservedWorldFact() {
        UUID subject = UUID.randomUUID();
        UUID speaker = UUID.randomUUID();
        PACMind mind = new PACMind(subject);
        mind.hear(SpeechMessage.create(
                speaker, "Player", subject, SpeechAct.STATEMENT,
                "There is a cave north of the river.", 120L));

        PACReasoningCore.ReasoningSnapshot reasoning = mind.reasoningCore().snapshot();
        assertTrue(reasoning.activeGoals().stream().anyMatch(
                goal -> goal.kind() == PACReasoningCore.GoalKind.UNDERSTAND_NOVEL_EXPERIENCE
                        && goal.target().contains("There is a cave north of the river")));
        assertEquals(0, reasoning.beliefCount(),
                "A player's statement is a report to understand, not direct evidence of a world fact.");
        assertEquals(0, reasoning.worldRelationCount());
    }

    @Test
    void learnedCraftingRecipeConceptsAreUniqueAndBoundedToTheSubjectsPrivateMemory() {
        PACMind mind = new PACMind(UUID.randomUUID());
        mind.experience(new Experience(
                1L, Experience.Kind.DISCOVERY,
                "learned_crafting_recipe:minecraft:wooden_pickaxe|result:minecraft:wooden_pickaxe",
                null, Map.of("novelty", 0.9D)));
        mind.experience(new Experience(
                2L, Experience.Kind.DISCOVERY,
                "learned_crafting_recipe:minecraft:wooden_pickaxe|result:minecraft:wooden_pickaxe",
                null, Map.of("novelty", 0.8D)));
        mind.experience(new Experience(
                3L, Experience.Kind.DISCOVERY,
                "learned_crafting_recipe:minecraft:shield|result:minecraft:shield",
                null, Map.of("novelty", 0.9D)));

        assertEquals(2, mind.experienceConceptsWithPrefix(
                Experience.Kind.DISCOVERY, "learned_crafting_recipe:", 64).size());
        assertEquals(1, mind.experienceConceptsWithPrefix(
                Experience.Kind.DISCOVERY, "learned_crafting_recipe:", 1).size());
        assertTrue(mind.experienceConceptsWithPrefix(
                Experience.Kind.DISCOVERY, "learned_crafting_recipe:", 64)
                .get(0).contains("wooden_pickaxe"));
        assertTrue(mind.experienceConceptsWithPrefix(
                Experience.Kind.DISCOVERY, "some_other_prefix:", 64).isEmpty());
    }

    @Test
    void greetingsDoNotCreateUnnecessaryEpistemicGoals() {
        PACMind mind = new PACMind(UUID.randomUUID());
        mind.hear(SpeechMessage.create(
                UUID.randomUUID(), "Player", null, SpeechAct.GREETING, "Hello.", 10L));

        assertTrue(mind.reasoningCore().snapshot().activeGoals().isEmpty());
    }

    @Test
    void secondHandReportConfidenceIsPrivateAndSurvivesSaveAndLoad() {
        UUID subject = UUID.randomUUID();
        UUID reporter = UUID.randomUUID();
        UUID reportedPerson = UUID.randomUUID();
        PACMind mind = new PACMind(subject);

        mind.receiveSocialReport(reportedPerson, "Morplin", 0.8D, 0.55D, reporter, 120L);

        assertEquals(0.55D, mind.latestSocialReportReliability("Morplin"), 1.0e-9D);
        assertEquals(0.0D, mind.latestSocialReportReliability("Someone else"), 1.0e-9D);
        PACMind restored = PACMind.load(mind.save());
        assertEquals(0.55D, restored.latestSocialReportReliability("Morplin"), 1.0e-9D);
    }

    @Test
    void heardSpeechSurvivesWorldSaveAndLoad() {
        UUID subject = UUID.randomUUID();
        UUID speaker = UUID.randomUUID();
        PACMind mind = new PACMind(subject);
        mind.hear(SpeechMessage.create(speaker, "Pax", null, SpeechAct.STATEMENT,
                "I found something unusual.", 99L));

        CompoundTag save = mind.save();
        PACMind restored = PACMind.load(save);

        assertEquals(subject, restored.subjectId());
        assertEquals(1, restored.snapshot().autobiographicalEpisodeCount());
        assertTrue(restored.recentExperiences(1).get(0).concept().contains("I found something unusual."));
    }
}
