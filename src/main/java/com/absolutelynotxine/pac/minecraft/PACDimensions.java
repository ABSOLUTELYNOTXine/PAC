package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.PACMod;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.ResourceKey;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.Vec3;

import java.util.UUID;
import net.minecraft.world.level.portal.PortalInfo;
import net.minecraftforge.common.util.ITeleporter;

public final class PACDimensions {
    public static final ResourceKey<Level> LIMBO = ResourceKey.create(
            Registries.DIMENSION, new ResourceLocation(PACMod.MOD_ID, "limbo"));

    private PACDimensions() {
    }

    /**
     * Stable arrival position inside the clear centre pad. The floor surface is
     * at Y=70, so entity feet must be at Y=71 rather than intersecting the block.
     */
    public static Vec3 limboArrivalPosition(UUID entityId) {
        int hash = entityId == null ? 0 : entityId.hashCode();
        int x = Math.floorMod(hash, 11) - 5;
        int z = Math.floorMod(Integer.rotateLeft(hash, 13), 11) - 5;
        if (!PACLimboArchitecture.isArrivalPad(x, z)) {
            x = 0;
            z = 0;
        }
        return new Vec3(x + 0.5D, PACLimboArchitecture.FLOOR_Y + 1.0D, z + 0.5D);
    }

    /**
     * Ends the subject's living-world life but preserves movement and agency
     * inside Limbo. The terminal marker prevents a return to living dimensions.
     */
    public static boolean transferTerminalShell(Entity subject, ServerLevel limbo) {
        if (subject == null || limbo == null || subject.level().isClientSide) {
            return false;
        }

        boolean wasInvulnerable = subject.isInvulnerable();
        Vec3 arrival = limboArrivalPosition(subject.getUUID());
        subject.getPersistentData().putBoolean("pac_terminal_death", true);
        subject.getPersistentData().putBoolean("pac_limbo_resident", true);
        subject.setInvulnerable(true);
        subject.setNoGravity(false);
        subject.setSilent(false);
        subject.setDeltaMovement(Vec3.ZERO);

        ITeleporter teleporter = new ITeleporter() {
            @Override
            public PortalInfo getPortalInfo(
                    Entity entity,
                    ServerLevel destination,
                    java.util.function.Function<ServerLevel, PortalInfo> defaultPortalInfo
            ) {
                return new PortalInfo(
                        arrival,
                        Vec3.ZERO,
                        entity.getYRot(),
                        entity.getXRot()
                );
            }
        };

        Entity transferred = subject.changeDimension(limbo, teleporter);
        if (transferred == null) {
            subject.getPersistentData().remove("pac_terminal_death");
            subject.getPersistentData().remove("pac_limbo_resident");
            subject.setInvulnerable(wasInvulnerable);
            return false;
        }

        transferred.getPersistentData().putBoolean("pac_terminal_death", true);
        transferred.getPersistentData().putBoolean("pac_limbo_resident", true);
        transferred.setInvulnerable(true);
        transferred.setNoGravity(false);
        transferred.setSilent(false);
        transferred.setDeltaMovement(Vec3.ZERO);
        transferred.teleportTo(arrival.x, arrival.y, arrival.z);
        return true;
    }
}
