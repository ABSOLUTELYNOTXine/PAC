package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACSurfaceMemoryKeyTest {
    @Test
    void identicalCoordinatesInDifferentDimensionsRemainSeparate() {
        long position = 12_345_678L;

        String overworld = PACSubjectEntity.surfaceMemoryKey("minecraft:overworld", position);
        String nether = PACSubjectEntity.surfaceMemoryKey("minecraft:the_nether", position);

        assertNotEquals(overworld, nether);
    }

    @Test
    void sameDimensionAndPositionProduceStableMemoryKey() {
        long position = -7_654_321L;

        assertEquals(
                PACSubjectEntity.surfaceMemoryKey("minecraft:the_end", position),
                PACSubjectEntity.surfaceMemoryKey("minecraft:the_end", position)
        );
    }

    @Test
    void surfaceMemoryKeyRejectsMissingDimensionIdentity() {
        assertThrows(IllegalArgumentException.class,
                () -> PACSubjectEntity.surfaceMemoryKey(null, 1L));
        assertThrows(IllegalArgumentException.class,
                () -> PACSubjectEntity.surfaceMemoryKey(" ", 1L));
    }
}
