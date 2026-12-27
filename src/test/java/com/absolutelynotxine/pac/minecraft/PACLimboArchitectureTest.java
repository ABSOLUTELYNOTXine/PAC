package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACLimboArchitectureTest {
    @Test
    void layoutIsFiniteAndUsesAnInvisiblePlayableBoundary() {
        assertTrue(PACLimboArchitecture.isInsidePlayableBounds(-64, 0));
        assertTrue(PACLimboArchitecture.isInsidePlayableBounds(63, 63));
        assertFalse(PACLimboArchitecture.isInsidePlayableBounds(64, 0));
        assertFalse(PACLimboArchitecture.isInsidePlayableBounds(0, -65));

        assertEquals(PACLimboArchitecture.BlockKind.BARRIER,
                PACLimboArchitecture.blockKindAt(-64, 4, 0));
        assertEquals(PACLimboArchitecture.BlockKind.WHITE_CONCRETE,
                PACLimboArchitecture.blockKindAt(-63, 1, 0));
        assertEquals(PACLimboArchitecture.BlockKind.UNCHANGED,
                PACLimboArchitecture.blockKindAt(0, 40, 0));
    }

    @Test
    void whiteSurfaceIsContinuousAndTheSkyIsNotFilledByArchitecture() {
        for (int x = -63; x <= 62; x += 7) {
            for (int z = -63; z <= 62; z += 7) {
                assertEquals(PACLimboArchitecture.BlockKind.WHITE_CONCRETE,
                        PACLimboArchitecture.blockKindAt(x, 1, z));
            }
        }
        assertEquals(PACLimboArchitecture.BlockKind.UNCHANGED,
                PACLimboArchitecture.blockKindAt(0, 40, 0));
        assertEquals(PACLimboArchitecture.BlockKind.UNCHANGED,
                PACLimboArchitecture.blockKindAt(0, 80, 0));
    }

    @Test
    void organicStrandsArePresentAndDeterministic() {
        int organicBlocks = 0;
        for (int x = -63; x <= 62; x++) {
            for (int z = -63; z <= 62; z++) {
                for (int y = 2; y <= 16; y++) {
                    PACLimboArchitecture.BlockKind kind =
                            PACLimboArchitecture.blockKindAt(x, y, z);
                    if (kind == PACLimboArchitecture.BlockKind.ROOTED_DIRT
                            || kind == PACLimboArchitecture.BlockKind.DIRT
                            || kind == PACLimboArchitecture.BlockKind.COARSE_DIRT
                            || kind == PACLimboArchitecture.BlockKind.GRAVEL
                            || kind == PACLimboArchitecture.BlockKind.STONE) {
                        organicBlocks++;
                    }
                    assertEquals(kind, PACLimboArchitecture.blockKindAt(x, y, z));
                }
            }
        }
        assertTrue(organicBlocks > 1500, "Limbo should contain substantial organic structures");
    }

    @Test
    void generatedStructuresUseOnlyTheOrganicPalette() {
        for (int x = -63; x <= 62; x += 3) {
            for (int z = -63; z <= 62; z += 3) {
                for (int y = 2; y <= 16; y++) {
                    PACLimboArchitecture.BlockKind kind =
                            PACLimboArchitecture.blockKindAt(x, y, z);
                    assertTrue(kind == PACLimboArchitecture.BlockKind.UNCHANGED
                                    || kind == PACLimboArchitecture.BlockKind.BARRIER
                                    || kind == PACLimboArchitecture.BlockKind.ROOTED_DIRT
                                    || kind == PACLimboArchitecture.BlockKind.DIRT
                                    || kind == PACLimboArchitecture.BlockKind.COARSE_DIRT
                                    || kind == PACLimboArchitecture.BlockKind.GRAVEL
                                    || kind == PACLimboArchitecture.BlockKind.STONE,
                            "Unexpected generated block kind: " + kind);
                }
            }
        }
    }
}
