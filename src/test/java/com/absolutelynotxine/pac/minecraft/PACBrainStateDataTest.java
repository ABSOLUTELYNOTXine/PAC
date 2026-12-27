package com.absolutelynotxine.pac.minecraft;

import net.minecraft.nbt.CompoundTag;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACBrainStateDataTest {
    @Test
    void emptyStateRoundTripsWithoutAllocatingModelMemory() {
        PACBrainStateData state = new PACBrainStateData();
        CompoundTag saved = state.save();

        PACBrainStateData restored = new PACBrainStateData();
        assertTrue(restored.load(saved));
        assertFalse(restored.isInitialized());
        assertEquals(0, restored.memoryCursor());
        assertEquals(PACBrainStateData.HIDDEN_SIZE, restored.selfState().length);
        assertEquals(PACBrainStateData.MEMORY_SLOTS * PACBrainStateData.HIDDEN_SIZE,
                restored.memoryKeys().length);
    }

    @Test
    void completePrivateRecurrentAndAssociativeStateRoundTrips() {
        PACBrainStateData state = new PACBrainStateData();
        float[] self = vector(PACBrainStateData.HIDDEN_SIZE, 0.01F);
        float[] world = vector(PACBrainStateData.HIDDEN_SIZE, 0.02F);
        float[] recurrent = vector(PACBrainStateData.HIDDEN_SIZE, 0.03F);
        float[] keys = vector(PACBrainStateData.MEMORY_SLOTS * PACBrainStateData.HIDDEN_SIZE, 0.04F);
        float[] values = vector(PACBrainStateData.MEMORY_SLOTS * PACBrainStateData.HIDDEN_SIZE, 0.05F);
        byte[] valid = new byte[PACBrainStateData.MEMORY_SLOTS];
        valid[0] = 1;
        valid[7] = 1;

        state.replace(self, world, recurrent, keys, values, valid, 7);
        CompoundTag saved = state.save();

        PACBrainStateData restored = new PACBrainStateData();
        assertTrue(restored.load(saved));
        assertTrue(restored.isInitialized());
        assertEquals(7, restored.memoryCursor());
        assertArrayEquals(self, restored.selfState());
        assertArrayEquals(world, restored.worldState());
        assertArrayEquals(recurrent, restored.recurrentState());
        assertArrayEquals(keys, restored.memoryKeys());
        assertArrayEquals(values, restored.memoryValues());
        assertArrayEquals(valid, restored.memoryValid());
    }

    @Test
    void incompatibleOrMalformedNbtIsDiscardedAsAWhole() {
        PACBrainStateData state = new PACBrainStateData();
        state.replace(
                vector(PACBrainStateData.HIDDEN_SIZE, 0.1F),
                vector(PACBrainStateData.HIDDEN_SIZE, 0.2F),
                vector(PACBrainStateData.HIDDEN_SIZE, 0.3F),
                vector(PACBrainStateData.MEMORY_SLOTS * PACBrainStateData.HIDDEN_SIZE, 0.4F),
                vector(PACBrainStateData.MEMORY_SLOTS * PACBrainStateData.HIDDEN_SIZE, 0.5F),
                new byte[PACBrainStateData.MEMORY_SLOTS],
                3
        );

        CompoundTag wrongVersion = state.save();
        wrongVersion.putInt("observation_schema_version", 1);
        PACBrainStateData restored = new PACBrainStateData();
        assertFalse(restored.load(wrongVersion));
        assertFalse(restored.isInitialized());
        assertEquals(0, restored.memoryCursor());

        CompoundTag brokenArray = state.save();
        brokenArray.putIntArray("memory_values", new int[12]);
        assertFalse(restored.load(brokenArray));
        assertFalse(restored.isInitialized());
    }

    @Test
    void floatBitPatternsAndReturnedSnapshotsArePreservedExactly() {
        PACBrainStateData state = new PACBrainStateData();
        float[] self = vector(PACBrainStateData.HIDDEN_SIZE, 0.001F);
        self[0] = -0.0F;
        self[1] = Float.MIN_NORMAL;
        float[] world = vector(PACBrainStateData.HIDDEN_SIZE, 0.002F);
        float[] recurrent = vector(PACBrainStateData.HIDDEN_SIZE, 0.003F);
        float[] keys = vector(PACBrainStateData.MEMORY_SLOTS * PACBrainStateData.HIDDEN_SIZE, 0.004F);
        float[] values = vector(PACBrainStateData.MEMORY_SLOTS * PACBrainStateData.HIDDEN_SIZE, 0.005F);
        byte[] valid = new byte[PACBrainStateData.MEMORY_SLOTS];

        state.replace(self, world, recurrent, keys, values, valid, 0);
        float[] exposed = state.selfState();
        exposed[0] = 99.0F;
        assertEquals(Float.floatToRawIntBits(-0.0F),
                Float.floatToRawIntBits(state.selfState()[0]));

        PACBrainStateData restored = new PACBrainStateData();
        assertTrue(restored.load(state.save()));
        assertEquals(Float.floatToRawIntBits(-0.0F),
                Float.floatToRawIntBits(restored.selfState()[0]));
        assertEquals(Float.floatToRawIntBits(Float.MIN_NORMAL),
                Float.floatToRawIntBits(restored.selfState()[1]));
    }

    @Test
    void invalidStateCannotBeCommitted() {
        PACBrainStateData state = new PACBrainStateData();
        float[] vector = vector(PACBrainStateData.HIDDEN_SIZE, 0.1F);
        float[] memory = vector(PACBrainStateData.MEMORY_SLOTS * PACBrainStateData.HIDDEN_SIZE, 0.2F);
        byte[] valid = new byte[PACBrainStateData.MEMORY_SLOTS];

        assertThrows(IllegalArgumentException.class,
                () -> state.replace(vector, vector, vector, memory, memory, valid,
                        PACBrainStateData.MEMORY_SLOTS));
        assertThrows(IllegalArgumentException.class,
                () -> state.replace(vector, vector, vector, memory, memory,
                        new byte[PACBrainStateData.MEMORY_SLOTS - 1], 0));

        float[] nonFinite = vector.clone();
        nonFinite[17] = Float.NaN;
        assertThrows(IllegalArgumentException.class,
                () -> state.replace(nonFinite, vector, vector, memory, memory, valid, 0));
        assertFalse(state.isInitialized());
    }

    private static float[] vector(int size, float increment) {
        float[] values = new float[size];
        for (int index = 0; index < size; index++) {
            values[index] = index * increment;
        }
        return values;
    }
}
