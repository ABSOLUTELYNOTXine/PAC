package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class PACSmoothMoveControlTest {
    @Test
    void largeBodyTurnsAreLimitedToTwelveDegreesPerTick() {
        assertEquals(12.0F, PACSmoothMoveControl.limitYawDelta(90.0F), 1.0e-6F);
        assertEquals(-12.0F, PACSmoothMoveControl.limitYawDelta(-170.0F), 1.0e-6F);
    }

    @Test
    void smallTurnsAreNotArtificiallySlowed() {
        assertEquals(5.0F, PACSmoothMoveControl.limitYawDelta(5.0F), 1.0e-6F);
        assertEquals(-8.0F, PACSmoothMoveControl.limitYawDelta(-8.0F), 1.0e-6F);
    }

    @Test
    void wrappedAnglesTakeTheShortestDirection() {
        assertEquals(-10.0F, PACSmoothMoveControl.limitYawDelta(350.0F), 1.0e-6F);
        assertEquals(10.0F, PACSmoothMoveControl.limitYawDelta(-350.0F), 1.0e-6F);
    }

    @Test
    void invalidAngleDeltasCannotSnapTheBody() {
        assertEquals(0.0F, PACSmoothMoveControl.limitYawDelta(Float.NaN), 1.0e-6F);
        assertEquals(0.0F, PACSmoothMoveControl.limitYawDelta(Float.POSITIVE_INFINITY), 1.0e-6F);
    }
}
