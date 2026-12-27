package com.absolutelynotxine.pac.minecraft;

import net.minecraft.core.Direction;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACMinecraftObservationAdapterTest {
    @Test
    void matchesThePacLabV2TensorContract() {
        assertEquals(2, PACMinecraftObservationAdapter.SCHEMA_VERSION);
        assertEquals(128, PACMinecraftObservationAdapter.OBSERVATION_SIZE);
        assertEquals(12, PACMinecraftObservationAdapter.ACTION_SIZE);
        assertEquals(10.0F, PACMinecraftObservationAdapter.VISION_RANGE);
        assertEquals(4.5F, PACMinecraftObservationAdapter.BLOCK_REACH);
    }

    @Test
    void localCoordinatesUseTheSubjectAnchorAndSaturateAtTwelveBlocks() {
        assertEquals(0.0F, PACMinecraftObservationAdapter.normalizeLocalPosition(100.0, 100.0));
        assertEquals(0.5F, PACMinecraftObservationAdapter.normalizeLocalPosition(106.0, 100.0));
        assertEquals(-0.5F, PACMinecraftObservationAdapter.normalizeLocalPosition(94.0, 100.0));
        assertEquals(1.0F, PACMinecraftObservationAdapter.normalizeLocalPosition(130.0, 100.0));
        assertEquals(-1.0F, PACMinecraftObservationAdapter.normalizeLocalPosition(70.0, 100.0));
    }

    @Test
    void reticleFaceChannelsMatchPacLabV2Order() {
        assertEquals(0, PACMinecraftObservationAdapter.faceIndex(Direction.WEST));
        assertEquals(1, PACMinecraftObservationAdapter.faceIndex(Direction.EAST));
        assertEquals(2, PACMinecraftObservationAdapter.faceIndex(Direction.DOWN));
        assertEquals(3, PACMinecraftObservationAdapter.faceIndex(Direction.UP));
        assertEquals(4, PACMinecraftObservationAdapter.faceIndex(Direction.NORTH));
        assertEquals(5, PACMinecraftObservationAdapter.faceIndex(Direction.SOUTH));
    }

    @Test
    void normalizationAndInventoryScalingAreBounded() {
        assertEquals(1.0F, PACMinecraftObservationAdapter.clamp(3.0F, 0.0F, 1.0F));
        assertEquals(0.0F, PACMinecraftObservationAdapter.clamp(-1.0F, 0.0F, 1.0F));
        assertEquals(0.5F, PACMinecraftObservationAdapter.clamp(0.5F, 0.0F, 1.0F));
    }
}
