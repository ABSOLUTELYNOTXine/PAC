package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACLimboArchitectureTest {
    @Test
    void layoutIsFiniteAndHasAVisiblePerimeter() {
        assertTrue(PACLimboArchitecture.isInsidePlayableBounds(-64, 0));
        assertTrue(PACLimboArchitecture.isInsidePlayableBounds(63, 63));
        assertFalse(PACLimboArchitecture.isInsidePlayableBounds(64, 0));
        assertFalse(PACLimboArchitecture.isInsidePlayableBounds(0, -65));

        assertEquals(PACLimboArchitecture.BlockKind.BARRIER,
                PACLimboArchitecture.blockKindAt(-64, 4, 0));
        assertEquals(PACLimboArchitecture.BlockKind.WHITE_CONCRETE,
                PACLimboArchitecture.blockKindAt(-63, 4, 0));
    }

    @Test
    void centralHallHasAHighCeilingAndAFloorAccent() {
        assertEquals(PACLimboArchitecture.BlockKind.SMOOTH_QUARTZ,
                PACLimboArchitecture.blockKindAt(1, 13, 1));
        assertEquals(PACLimboArchitecture.BlockKind.LIGHT_GRAY_CONCRETE,
                PACLimboArchitecture.blockKindAt(0, 1, 0));
    }

    @Test
    void roomsAndCorridorLoopHaveDeterministicSurfaces() {
        assertEquals(PACLimboArchitecture.BlockKind.SMOOTH_QUARTZ,
                PACLimboArchitecture.blockKindAt(0, 9, -21));
        assertEquals(PACLimboArchitecture.BlockKind.LIGHT_GRAY_CONCRETE,
                PACLimboArchitecture.blockKindAt(20, 5, 4));
        assertEquals(PACLimboArchitecture.BlockKind.SMOOTH_QUARTZ,
                PACLimboArchitecture.blockKindAt(5, 8, -46));
        assertEquals(PACLimboArchitecture.BlockKind.UNCHANGED,
                PACLimboArchitecture.blockKindAt(30, 5, 30));
    }
}
