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
    void greetingsDoNotCreateUnnecessaryEpistemicGoals() {
        PACMind mind = new PACMind(UUID.randomUUID());
        mind.hear(SpeechMessage.create(
                UUID.randomUUID(), "Player", null, SpeechAct.GREETING, "Hello.", 10L));

        assertTrue(mind.reasoningCore().snapshot().activeGoals().isEmpty());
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
