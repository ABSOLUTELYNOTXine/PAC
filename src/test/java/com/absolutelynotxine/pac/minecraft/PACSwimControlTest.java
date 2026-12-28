package com.absolutelynotxine.pac.minecraft;

import net.minecraft.world.phys.Vec3;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACSwimControlTest {
    @Test
    void swimAccelerationIsBoundedRatherThanSnappingToAConstantVelocity() {
        Vec3 first = PACSwimControl.steer(Vec3.ZERO, new Vec3(10.0D, 0.0D, 0.0D));
        assertTrue(first.x > 0.0D);
        assertTrue(first.x < PACSwimControl.PLAYER_SWIM_HORIZONTAL_SPEED);
        assertEquals(0.0D, first.y, 1.0e-9);
    }

    @Test
    void changingDirectionDoesNotInstantlyReverseTheBody() {
        Vec3 current = new Vec3(0.10D, 0.0D, 0.0D);
        Vec3 next = PACSwimControl.steer(current, new Vec3(-10.0D, 0.0D, 0.0D));
        assertTrue(next.x > 0.0D);
        assertTrue(next.x < current.x);
    }

    @Test
    void repeatedSteeringStaysWithinPlayerSwimSpeedCaps() {
        Vec3 velocity = Vec3.ZERO;
        for (int tick = 0; tick < 120; tick++) {
            velocity = PACSwimControl.steer(velocity, new Vec3(4.0D, 2.0D, -3.0D));
            assertTrue(velocity.horizontalDistance()
                    <= PACSwimControl.PLAYER_SWIM_HORIZONTAL_SPEED + 1.0e-9D);
            assertTrue(Math.abs(velocity.y)
                    <= PACSwimControl.PLAYER_SWIM_VERTICAL_SPEED + 1.0e-9D);
        }
    }

    @Test
    void neutralWaterControlDampsDriftWithoutInventingUpwardMotion() {
        assertEquals(Vec3.ZERO, PACSwimControl.idle(Vec3.ZERO));
        Vec3 drift = new Vec3(0.10D, -0.05D, 0.08D);
        Vec3 damped = PACSwimControl.idle(drift);
        assertTrue(damped.horizontalDistance() < drift.horizontalDistance());
        assertTrue(Math.abs(damped.y) < Math.abs(drift.y));
        assertTrue(damped.y < 0.0D);
    }

    @Test
    void surfaceSeekingProducesAnUpwardVelocityWithoutTeleporting() {
        Vec3 steered = PACSwimControl.steer(Vec3.ZERO, new Vec3(0.0D, 4.0D, 0.0D));

        assertTrue(steered.y > 0.0D);
        assertTrue(steered.y <= PACSwimControl.PLAYER_SWIM_VERTICAL_SPEED);
        assertTrue(steered.length() < PACSwimControl.PLAYER_SWIM_VERTICAL_SPEED);
    }

    @Test
    void changingDirectionIsAccelerationLimited() {
        Vec3 current = new Vec3(0.10D, 0.0D, 0.0D);
        Vec3 steered = PACSwimControl.steer(current, new Vec3(0.0D, 0.0D, 1.0D));

        assertTrue(steered.x > 0.0D, "The old direction should decay rather than reverse instantly.");
        assertTrue(steered.z > 0.0D, "The new direction should begin accelerating smoothly.");
        assertTrue(steered.distanceTo(current) < 0.04D);
    }

    @Test
    void idleWaterControlDampsDriftWithoutAddingAnUpwardCommand() {
        Vec3 current = new Vec3(0.10D, -0.08D, 0.05D);
        Vec3 idle = PACSwimControl.idle(current);

        assertEquals(current.x * 0.62D, idle.x, 1.0E-9D);
        assertEquals(current.y * 0.30D, idle.y, 1.0E-9D);
        assertEquals(current.z * 0.62D, idle.z, 1.0E-9D);
        assertTrue(idle.y < 0.0D);
    }

    @Test
    void swimmingVelocityIsCappedInBothAxes() {
        Vec3 steered = PACSwimControl.steer(
                new Vec3(2.0D, 2.0D, 2.0D),
                new Vec3(-1.0D, -1.0D, 0.0D)
        );
        double horizontalSpeed = Math.sqrt(steered.x * steered.x + steered.z * steered.z);

        assertTrue(horizontalSpeed <= PACSwimControl.PLAYER_SWIM_HORIZONTAL_SPEED + 1.0E-9D);
        assertTrue(Math.abs(steered.y) <= PACSwimControl.PLAYER_SWIM_VERTICAL_SPEED + 1.0E-9D);
    }

    @Test
    void nonFiniteInputsCannotProduceNonFiniteSwimmingVelocity() {
        Vec3 invalidCurrent = new Vec3(Double.NaN, Double.POSITIVE_INFINITY, 0.0D);
        Vec3 invalidTarget = new Vec3(0.0D, Double.NaN, 0.0D);

        Vec3 fromInvalidCurrent = PACSwimControl.steer(invalidCurrent, new Vec3(0.0D, 1.0D, 0.0D));
        Vec3 fromInvalidTarget = PACSwimControl.steer(new Vec3(0.02D, 0.0D, 0.0D), invalidTarget);

        assertFinite(fromInvalidCurrent);
        assertFinite(fromInvalidTarget);
    }

    private static void assertFinite(Vec3 value) {
        assertTrue(Double.isFinite(value.x));
        assertTrue(Double.isFinite(value.y));
        assertTrue(Double.isFinite(value.z));
    }
}
