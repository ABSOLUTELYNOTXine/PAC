package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACSurfaceMemoryKeyTest {
    @Test
    void identicalCoordinatesInDifferentDimensionsRemainSeparate() {
        long position = 12_345_678L;

        String overworld = PACSurfaceMemoryKey.create("minecraft:overworld", position);
        String nether = PACSurfaceMemoryKey.create("minecraft:the_nether", position);

        assertNotEquals(overworld, nether);
    }

    @Test
    void sameDimensionAndPositionProduceStableMemoryKey() {
        long position = -7_654_321L;

        assertEquals(
                PACSurfaceMemoryKey.create("minecraft:the_end", position),
                PACSurfaceMemoryKey.create("minecraft:the_end", position)
        );
    }

    @Test
    void legacySurfaceEntriesUseTheDimensionWhereTheSubjectLoads() {
        assertEquals("minecraft:the_nether",
                PACSurfaceMemoryKey.resolveSavedDimension(null, "minecraft:the_nether"));
        assertEquals("minecraft:the_nether",
                PACSurfaceMemoryKey.resolveSavedDimension("", "minecraft:the_nether"));
        assertEquals("minecraft:the_end",
                PACSurfaceMemoryKey.resolveSavedDimension("minecraft:the_end", "minecraft:the_nether"));
    }

    @Test
    void savedSurfaceDimensionRequiresAValidCurrentDimensionForMigration() {
        assertThrows(IllegalArgumentException.class,
                () -> PACSurfaceMemoryKey.resolveSavedDimension(null, " "));
    }

    @Test
    void surfaceMemoryKeyRejectsMissingDimensionIdentity() {
        assertThrows(IllegalArgumentException.class,
                () -> PACSurfaceMemoryKey.create(null, 1L));
        assertThrows(IllegalArgumentException.class,
                () -> PACSurfaceMemoryKey.create(" ", 1L));
    }
}
