package com.absolutelynotxine.pac.core;

import net.minecraft.nbt.CompoundTag;
import org.junit.jupiter.api.Test;

import java.util.Map;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

class PACMindPersistenceTest {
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
