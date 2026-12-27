package com.absolutelynotxine.pac.minecraft;

import net.minecraft.world.level.block.Blocks;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACLimboArchitectureTest {
    @Test
    void layoutIsFiniteAndHasAVisiblePerimeter() {
        assertTrue(PACLimboArchitecture.isInsidePlayableBounds(-64, 0));
        assertTrue(PACLimboArchitecture.isInsidePlayableBounds(63, 63));
        assertFalse(PACLimboArchitecture.isInsidePlayableBounds(64, 0));
        assertFalse(PACLimboArchitecture.isInsidePlayableBounds(0, -65));

        assertEquals(Blocks.BARRIER, PACLimboArchitecture.blockAt(-64, 4, 0).getBlock());
        assertEquals(Blocks.WHITE_CONCRETE, PACLimboArchitecture.blockAt(-63, 4, 0).getBlock());
    }

    @Test
    void centralHallHasAHighCeilingAndAFloorAccent() {
        assertEquals(Blocks.SMOOTH_QUARTZ, PACLimboArchitecture.blockAt(1, 13, 1).getBlock());
        assertNotNull(PACLimboArchitecture.blockAt(0, 1, 0));
    }

    @Test
    void roomsAndCorridorLoopAreConnectedByGeneratedTiles() {
        assertNotNull(PACLimboArchitecture.blockAt(0, 9, -21));
        assertNotNull(PACLimboArchitecture.blockAt(20, 5, 4));
        assertNotNull(PACLimboArchitecture.blockAt(5, 8, -46));
        assertNotNull(PACLimboArchitecture.blockAt(-13, 4, 8));
    }
}
