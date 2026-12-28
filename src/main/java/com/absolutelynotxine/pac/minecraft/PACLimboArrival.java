package com.absolutelynotxine.pac.minecraft;

import net.minecraft.world.phys.Vec3;

import java.util.UUID;

/** Pure, deterministic Limbo arrival-coordinate policy with no registry dependencies. */
public final class PACLimboArrival {
    private static final int MAX_OFFSET = 5;

    private PACLimboArrival() {
    }

    public static Vec3 position(UUID entityId) {
        int hash = entityId == null ? 0 : entityId.hashCode();
        int x = Math.floorMod(hash, MAX_OFFSET * 2 + 1) - MAX_OFFSET;
        int z = Math.floorMod(Integer.rotateLeft(hash, 13), MAX_OFFSET * 2 + 1) - MAX_OFFSET;
        if (!PACLimboArchitecture.isArrivalPad(x, z)) {
            x = 0;
            z = 0;
        }
        return new Vec3(
                x + 0.5D,
                PACLimboArchitecture.FLOOR_Y + 1.0D,
                z + 0.5D
        );
    }
}
