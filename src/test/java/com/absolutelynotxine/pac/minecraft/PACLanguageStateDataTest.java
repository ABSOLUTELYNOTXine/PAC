package com.absolutelynotxine.pac.minecraft;

import net.minecraft.nbt.CompoundTag;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACLanguageStateDataTest {
    @Test
    void recurrentStateIsCopiedAndRemainsPrivateToOneSubjectContainer() {
        PACLanguageStateData first = new PACLanguageStateData();
        float[][][] state = new float[2][1][48];
        state[0][0][0] = 0.125F;
        state[1][0][47] = -0.75F;

        assertTrue(first.update(state));
        state[0][0][0] = 99.0F;
        float[][][] snapshot = first.snapshot();

        assertEquals(0.125F, snapshot[0][0][0]);
        assertEquals(-0.75F, snapshot[1][0][47]);

        PACLanguageStateData second = new PACLanguageStateData();
        assertNull(second.snapshot());
    }

    @Test
    void recurrentStateSurvivesNbtRoundTripWithoutPrecisionLoss() {
        PACLanguageStateData original = new PACLanguageStateData();
        float[][][] state = new float[2][1][128];
        state[0][0][17] = 0.1234567F;
        state[1][0][127] = -0.9876543F;
        assertTrue(original.update(state));

        CompoundTag saved = new CompoundTag();
        original.save(saved);
        PACLanguageStateData restored = new PACLanguageStateData();
        restored.load(saved.getCompound("pac_language_state"));

        assertEquals(state[0][0][17], restored.snapshot()[0][0][17]);
        assertEquals(state[1][0][127], restored.snapshot()[1][0][127]);
    }

    @Test
    void malformedNonFiniteOrWrongShapeStateIsRejectedAsAWhole() {
        PACLanguageStateData data = new PACLanguageStateData();
        assertFalse(data.update(new float[][][]{{{Float.NaN}}}));
        assertFalse(data.update(new float[][][]{{new float[48]}, {new float[32]}}));
        assertNull(data.snapshot());

        CompoundTag malformed = new CompoundTag();
        CompoundTag child = new CompoundTag();
        child.putInt("schema", 1);
        child.putInt("layers", 2);
        child.putInt("hidden", 48);
        child.putIntArray("state", new int[12]);
        malformed.put("pac_language_state", child);
        data.load(malformed);
        assertNull(data.snapshot());
    }

    @Test
    void incompatibleArchitectureCanResetWithoutCorruptingTheSubjectMind() {
        PACLanguageStateData data = new PACLanguageStateData();
        assertTrue(data.update(new float[2][1][64]));
        assertTrue(data.isInitialized());

        data.reset();

        assertFalse(data.isInitialized());
        assertNull(data.snapshot());
    }
}
