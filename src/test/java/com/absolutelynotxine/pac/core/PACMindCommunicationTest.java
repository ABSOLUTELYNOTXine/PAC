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
