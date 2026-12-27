package com.absolutelynotxine.pac.core;

import net.minecraft.nbt.CompoundTag;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACCausalModelTest {
    @Test
    void interventionOutcomesUpdateOnlyTheirActionContextPair() {
        PACCausalModel model = new PACCausalModel();
        PACCausalModel.Prediction unseen = model.predict("walk", "open_ground");
        assertEquals(0, unseen.samples());
        assertEquals(0.0D, unseen.confidence(), 1.0e-9);

        model.observe("walk", "open_ground", 0.0D, 1.0D, 10L);
        PACCausalModel.Prediction learned = model.predict("walk", "open_ground");
        assertEquals(1, learned.samples());
        assertTrue(learned.expectedEffect() > 0.9D);
        assertTrue(learned.confidence() > 0.0D);

        PACCausalModel.Prediction unrelated = model.predict("walk", "loose_gravel");
        assertEquals(0, unrelated.samples());
        assertEquals(0.0D, unrelated.expectedEffect(), 1.0e-9);
    }

    @Test
    void predictionErrorAndModelSurviveSerialization() {
        PACCausalModel model = new PACCausalModel();
        double error = model.observe("walk", "stone", 0.8D, -0.4D, 42L);
        assertEquals(1.2D, error, 1.0e-9);

        CompoundTag save = model.save();
        PACCausalModel restored = PACCausalModel.load(save);
        PACCausalModel.Prediction prediction = restored.predict("walk", "stone");

        assertEquals(1, prediction.samples());
        assertEquals(-0.4D, prediction.expectedEffect(), 1.0e-9);
        assertEquals(1.2D, prediction.meanAbsoluteError(), 1.0e-9);
    }
}
