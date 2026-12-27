package com.absolutelynotxine.pac.minecraft;

import net.minecraft.world.phys.Vec3;
import org.junit.jupiter.api.Test;

import java.util.HashSet;
import java.util.Set;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

class PACLimboArchitectureTest {
    @Test
    void foundationIsBedrockThroughY69AndWhiteConcreteAtY70() {
        for (int x : new int[]{-2048, -64, 0, 63, 2048}) {
            for (int z : new int[]{-2048, -64, 0, 63, 2048}) {
                for (int y = 0; y < PACLimboArchitecture.FLOOR_Y; y++) {
                    assertEquals(PACLimboArchitecture.BlockKind.BEDROCK,
                            PACLimboArchitecture.blockKindAt(x, y, z));
                }
                assertEquals(PACLimboArchitecture.BlockKind.WHITE_CONCRETE,
                        PACLimboArchitecture.blockKindAt(x, 70, z));
            }
        }
    }

    @Test
    void thereAreNoFiniteBordersAndTheArrivalPadIsClear() {
        for (int coordinate : new int[]{-1_000_000, -64, 0, 63, 1_000_000}) {
            assertEquals(PACLimboArchitecture.BlockKind.WHITE_CONCRETE,
                    PACLimboArchitecture.blockKindAt(coordinate, 70, 0));
        }
        for (int x = -PACLimboArchitecture.ARRIVAL_CLEAR_RADIUS;
             x <= PACLimboArchitecture.ARRIVAL_CLEAR_RADIUS; x++) {
            for (int z = -PACLimboArchitecture.ARRIVAL_CLEAR_RADIUS;
                 z <= PACLimboArchitecture.ARRIVAL_CLEAR_RADIUS; z++) {
                if (PACLimboArchitecture.isArrivalPad(x, z)) {
                    for (int y = 71; y <= PACLimboArchitecture.STRAND_TOP_Y; y++) {
                        assertEquals(PACLimboArchitecture.BlockKind.UNCHANGED,
                                PACLimboArchitecture.blockKindAt(x, y, z));
                    }
                }
            }
        }
    }

    @Test
    void denseSpaghettiStrandsAreDeterministicAndContinueBeyondTheOldBorder() {
        int strandBlocks = 0;
        int farStrandBlocks = 0;
        for (int x = -160; x <= 160; x += 4) {
            for (int z = -160; z <= 160; z += 4) {
                for (int y = PACLimboArchitecture.STRAND_MIN_Y;
                     y <= PACLimboArchitecture.STRAND_TOP_Y; y += 2) {
                    PACLimboArchitecture.BlockKind kind =
                            PACLimboArchitecture.blockKindAt(x, y, z);
                    assertEquals(kind, PACLimboArchitecture.blockKindAt(x, y, z));
                    if (kind == PACLimboArchitecture.BlockKind.WHITE_CONCRETE) {
                        strandBlocks++;
                        if (Math.abs(x) > 100 || Math.abs(z) > 100) farStrandBlocks++;
                    }
                }
            }
        }
        assertTrue(strandBlocks > 500);
        assertTrue(farStrandBlocks > 100);
    }

    @Test
    void spaghettiUsesSeveralMaterialAccentsAndLightSources() {
        Set<Integer> materials = new HashSet<>();
        for (int x = -96; x <= 96; x += 4) {
            for (int z = -96; z <= 96; z += 4) {
                for (int y = PACLimboArchitecture.STRAND_MIN_Y;
                     y <= PACLimboArchitecture.STRAND_TOP_Y; y += 2) {
                    int material = PACLimboArchitecture.materialIndexAt(x, y, z);
                    if (material >= 0) materials.add(material);
                }
            }
        }
        assertTrue(materials.size() >= 6);
        assertTrue(materials.contains(7), "Material index 7 is the sea-lantern accent");
    }

    @Test
    void spaghettiNeverEntersTheWalkingCorridor() {
        for (int x = -96; x <= 96; x += 4) {
            for (int z = -96; z <= 96; z += 4) {
                if (PACLimboArchitecture.isArrivalPad(x, z)) continue;
                for (int y = 71; y < PACLimboArchitecture.STRAND_MIN_Y; y++) {
                    assertEquals(PACLimboArchitecture.BlockKind.UNCHANGED,
                            PACLimboArchitecture.blockKindAt(x, y, z));
                }
            }
        }
    }

    @Test
    void everyEntityReceivesAStableClearArrivalPositionAboveTheY70Floor() {
        for (int index = 0; index < 100; index++) {
            UUID id = UUID.randomUUID();
            Vec3 first = PACLimboArrival.position(id);
            Vec3 restored = PACLimboArrival.position(id);
            assertEquals(first.x, restored.x, 1.0e-9);
            assertEquals(first.y, restored.y, 1.0e-9);
            assertEquals(first.z, restored.z, 1.0e-9);
            assertEquals(71.0D, first.y, 1.0e-9);
            assertTrue(PACLimboArchitecture.isArrivalPad(
                    (int) Math.floor(first.x), (int) Math.floor(first.z)));
        }
    }
}
