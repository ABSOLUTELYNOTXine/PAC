package com.absolutelynotxine.pac.core;

import net.minecraft.nbt.CompoundTag;
import org.junit.jupiter.api.Test;

import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

class PACMindActionLearningTest {
    @Test
    void anObservedInterventionChangesTheNextPredictionAndIsPersisted() {
        PACMind mind = new PACMind(UUID.randomUUID());
        PACCausalModel.Prediction before = mind.predictActionOutcome("walk_to", "natural_soil");
        assertEquals(0, before.samples());

        mind.observeControlOutcome("natural_soil", 0.0D, 90L);
        mind.observeActionOutcome("walk_to", "natural_soil", 0.0D, 1.0D, 100L);
        PACCausalModel.Prediction after = mind.predictActionOutcome("walk_to", "natural_soil");
        assertEquals(1, after.samples());
        assertTrue(after.expectedEffect() > 0.9D);

        CompoundTag saved = mind.save();
        PACMind restored = PACMind.load(saved);
        PACCausalModel.Prediction persisted = restored.predictActionOutcome("walk_to", "natural_soil");
        assertEquals(after.expectedEffect(), persisted.expectedEffect(), 1.0e-9);
        assertEquals(after.samples(), persisted.samples());
        assertEquals(after.controlSamples(), persisted.controlSamples());
        assertEquals(1, restored.learnedControlContexts());
        assertEquals(2, restored.recentExperiences(10).stream()
                .filter(item -> item.kind() == Experience.Kind.ACTION_OUTCOME).count());
    }
}
