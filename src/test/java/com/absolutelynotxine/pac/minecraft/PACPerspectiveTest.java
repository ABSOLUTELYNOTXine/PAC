package com.absolutelynotxine.pac.minecraft;

import net.minecraft.world.phys.Vec3;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACPerspectiveTest {
    private static Vec3 directionAtDegrees(double degrees) {
        double radians = Math.toRadians(degrees);
        return new Vec3(Math.sin(radians), 0.0D, Math.cos(radians));
    }

    @Test
    void centralReticleDirectionIsInsideTheVisualCone() {
        assertTrue(PACPerspective.isInsideVisualCone(
                new Vec3(0.0D, 0.0D, 1.0D),
                new Vec3(0.0D, 0.0D, 8.0D)
        ));
    }

    @Test
    void eightyDegreeFieldAllowsFortyDegreesToEachSide() {
        Vec3 look = new Vec3(0.0D, 0.0D, 1.0D);
        assertTrue(PACPerspective.isInsideVisualCone(look, directionAtDegrees(39.0D)));
        assertFalse(PACPerspective.isInsideVisualCone(look, directionAtDegrees(41.0D)));
        assertFalse(PACPerspective.isInsideVisualCone(look, directionAtDegrees(180.0D)));
    }

    @Test
    void spectatorEntitiesAreOutsideThePerceptualWorld() {
        assertFalse(PACPerspective.isPerceptionEligible(true));
        assertTrue(PACPerspective.isPerceptionEligible(false));
    }

    @Test
    void zeroLengthDirectionsAreNeverVisible() {
        assertFalse(PACPerspective.isInsideVisualCone(Vec3.ZERO, new Vec3(0.0D, 0.0D, 1.0D)));
        assertFalse(PACPerspective.isInsideVisualCone(new Vec3(0.0D, 0.0D, 1.0D), Vec3.ZERO));
    }
}
