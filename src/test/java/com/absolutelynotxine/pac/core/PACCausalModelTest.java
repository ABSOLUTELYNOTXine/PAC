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

        model.observeControl("open_ground", 0.0D, 5L);
        model.observe("walk", "open_ground", 0.0D, 1.0D, 10L);
        PACCausalModel.Prediction learned = model.predict("walk", "open_ground");
        assertEquals(1, learned.samples());
        assertEquals(1, learned.controlSamples());
        assertTrue(learned.expectedEffect() > 0.9D);
        assertTrue(learned.confidence() > 0.0D);

        PACCausalModel.Prediction unrelated = model.predict("walk", "loose_gravel");
        assertEquals(0, unrelated.samples());
        assertEquals(0.0D, unrelated.expectedEffect(), 1.0e-9);
    }

    @Test
    void controlOutcomeIsSubtractedFromActionOutcome() {
        PACCausalModel model = new PACCausalModel();
        model.observeControl("sand", 0.25D, 10L);
        model.observe("walk_to", "sand", 0.60D, 0.85D, 20L);

        PACCausalModel.Prediction prediction = model.predict("walk_to", "sand");
        assertEquals(0.60D, prediction.expectedEffect(), 1.0e-9);
        assertEquals(0.25D, prediction.controlMeanEffect(), 1.0e-9);
        assertEquals(1, prediction.controlSamples());
    }

    @Test
    void aControlObservationDoesNotPretendAnUntriedActionWasPerformed() {
        PACCausalModel model = new PACCausalModel();
        model.observeControl("gravel", 0.4D, 10L);

        PACCausalModel.Prediction prediction = model.predict("walk_to", "gravel");
        assertEquals(0, prediction.samples());
        assertEquals(0, prediction.confidence(), 1.0e-9);
        assertEquals(0.0D, prediction.expectedEffect(), 1.0e-9);
    }

    @Test
    void predictionErrorAndBothExperimentTypesSurviveSerialization() {
        PACCausalModel model = new PACCausalModel();
        model.observeControl("stone", 0.0D, 41L);
        double error = model.observe("walk", "stone", 0.8D, -0.4D, 42L);
        assertEquals(1.2D, error, 1.0e-9);

        CompoundTag save = model.save();
        PACCausalModel restored = PACCausalModel.load(save);
        PACCausalModel.Prediction prediction = restored.predict("walk", "stone");

        assertEquals(1, prediction.samples());
        assertEquals(1, prediction.controlSamples());
        assertEquals(-0.4D, prediction.expectedEffect(), 1.0e-9);
        assertEquals(1.2D, prediction.meanAbsoluteError(), 1.0e-9);
        assertEquals(1, restored.size());
        assertEquals(1, restored.controlContextCount());
    }
}
