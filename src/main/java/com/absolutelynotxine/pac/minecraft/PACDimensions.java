package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.PACMod;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.ResourceKey;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.Vec3;

public final class PACDimensions {
    public static final ResourceKey<Level> LIMBO = ResourceKey.create(
            Registries.DIMENSION, new ResourceLocation(PACMod.MOD_ID, "limbo"));

    private PACDimensions() {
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
        subject.getPersistentData().putBoolean("pac_terminal_death", true);
        subject.getPersistentData().putBoolean("pac_limbo_resident", true);
        subject.setInvulnerable(true);
        subject.setNoGravity(false);
        subject.setSilent(false);
        subject.setDeltaMovement(Vec3.ZERO);

        Entity transferred = subject.changeDimension(limbo);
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
        transferred.teleportTo(0.5D, 2.0D, 0.5D);
        return true;
    }
}
