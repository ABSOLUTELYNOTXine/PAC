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
}
