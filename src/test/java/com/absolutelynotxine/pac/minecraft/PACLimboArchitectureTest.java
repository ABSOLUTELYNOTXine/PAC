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
    void limboHasNoFiniteBorderAndTheArrivalPadRemainsClear() {
        for (int coordinate : new int[]{-1_000_000, -64, 0, 63, 1_000_000}) {
            assertEquals(PACLimboArchitecture.BlockKind.WHITE_CONCRETE,
                    PACLimboArchitecture.blockKindAt(coordinate, 70, 0));
        }
        for (int x = -PACLimboArchitecture.ARRIVAL_CLEAR_RADIUS;
             x <= PACLimboArchitecture.ARRIVAL_CLEAR_RADIUS; x++) {
            for (int z = -PACLimboArchitecture.ARRIVAL_CLEAR_RADIUS;
                 z <= PACLimboArchitecture.ARRIVAL_CLEAR_RADIUS; z++) {
                if (!PACLimboArchitecture.isArrivalPad(x, z)) continue;
                continue;
            }
        }
        for (int x = -PACLimboArchitecture.ARRIVAL_CLEAR_RADIUS;
             x <= PACLimboArchitecture.ARRIVAL_CLEAR_RADIUS; x++) {
            for (int z = -PACLimboArchitecture.ARRIVAL_CLEAR_RADIUS;
                 z <= PACLimboArchitecture.ARRIVAL_CLEAR_RADIUS; z++) {
                if (!PACLimboArchitecture.isArrivalPad(x, z)) continue;
                for (int y = PACLimboArchitecture.FORM_MIN_Y;
                     y <= PACLimboArchitecture.FORM_TOP_Y; y++) {
                    assertEquals(PACLimboArchitecture.BlockKind.UNCHANGED,
                            PACLimboArchitecture.blockKindAt(x, y, z));
                }
            }
        }
    }

    @Test
    void formsBeginAtTheFloorAndAreDeterministicAcrossChunkBoundaries() {
        assertEquals(PACLimboArchitecture.FLOOR_Y + 1,
                PACLimboArchitecture.FORM_MIN_Y);
        int groundAnchors = 0;
        int upperFormBlocks = 0;
        int farFormBlocks = 0;
        for (int x = -256; x <= 256; x += 2) {
            for (int z = -256; z <= 256; z += 2) {
                PACLimboArchitecture.BlockKind ground =
                        PACLimboArchitecture.blockKindAt(x, PACLimboArchitecture.FORM_MIN_Y, z);
                if (ground == PACLimboArchitecture.BlockKind.LIMINAL_FORM) groundAnchors++;

                for (int y = PACLimboArchitecture.FORM_MIN_Y;
                     y <= PACLimboArchitecture.FORM_TOP_Y; y += 3) {
                    PACLimboArchitecture.BlockKind kind =
                            PACLimboArchitecture.blockKindAt(x, y, z);
                    assertEquals(kind, PACLimboArchitecture.blockKindAt(x, y, z));
                    if (kind == PACLimboArchitecture.BlockKind.LIMINAL_FORM && y > 80) {
                        upperFormBlocks++;
                        if (Math.abs(x) > 160 || Math.abs(z) > 160) farFormBlocks++;
                    }
                }
            }
        }
        assertTrue(groundAnchors > 20, "Some forms must visibly emerge from the floor");
        assertTrue(upperFormBlocks > 100, "The landscape should have tall, open forms");
        assertTrue(farFormBlocks > 10, "Forms must continue in distant chunks");
    }

    @Test
    void liminalFormsUseAConsistentPalePaletteWithSparseLightAccents() {
        Set<Integer> materials = new HashSet<>();
        for (int x = -160; x <= 160; x += 2) {
            for (int z = -160; z <= 160; z += 2) {
                for (int y = PACLimboArchitecture.FORM_MIN_Y;
                     y <= PACLimboArchitecture.FORM_TOP_Y; y += 2) {
                    int material = PACLimboArchitecture.materialIndexAt(x, y, z);
                    if (material >= 0) materials.add(material);
                }
            }
        }
        assertTrue(materials.size() >= 6);
        assertTrue(materials.contains(7), "Material index 7 is the sea-lantern accent");
    }

    @Test
    void formsRemainOpenRatherThanFillingLargeRoomVolumes() {
        int occupied = 0;
        int sampled = 0;
        for (int x = -64; x <= 64; x += 2) {
            for (int z = -64; z <= 64; z += 2) {
                for (int y = PACLimboArchitecture.FORM_MIN_Y;
                     y <= PACLimboArchitecture.FORM_TOP_Y; y += 2) {
                    sampled++;
                    if (PACLimboArchitecture.blockKindAt(x, y, z)
                            == PACLimboArchitecture.BlockKind.LIMINAL_FORM) {
                        occupied++;
                    }
                }
            }
        }
        assertTrue(occupied > 0);
        assertTrue(occupied < sampled / 3,
                "The forms should stay sparse and leave the space open");
    }

    @Test
    void blockStatesMatchThePureMaterialQuery() {
        for (int x = -64; x <= 64; x += 3) {
            for (int z = -64; z <= 64; z += 3) {
                for (int y = PACLimboArchitecture.FORM_MIN_Y;
                     y <= PACLimboArchitecture.FORM_TOP_Y; y += 3) {
                    int material = PACLimboArchitecture.materialIndexAt(x, y, z);
                    assertEquals(
                            material >= 0,
                            PACLimboArchitecture.blockKindAt(x, y, z)
                                    == PACLimboArchitecture.BlockKind.LIMINAL_FORM
                    );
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
