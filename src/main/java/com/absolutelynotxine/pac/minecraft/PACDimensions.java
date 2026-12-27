package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.PACMod;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.ResourceKey;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.Vec3;

public final class PACDimensions {
    public static final ResourceKey<Level> LIMBO = ResourceKey.create(
            Registries.DIMENSION, new ResourceLocation(PACMod.MOD_ID, "limbo"));

    private PACDimensions() { }

    public static boolean transferTerminalShell(Entity subject, ServerLevel limbo) {
        if (subject == null || limbo == null || subject.level().isClientSide) return false;
        subject.getPersistentData().putBoolean("pac_terminal_death", true);
        subject.setInvulnerable(true);
        subject.setNoGravity(true);
        subject.setSilent(true);
        subject.setDeltaMovement(Vec3.ZERO);
        if (subject instanceof Mob mob) {
            mob.setNoAi(true);
            mob.setTarget(null);
        }

        Entity transferred = subject.changeDimension(limbo);
        if (transferred == null) return false;
        transferred.setInvulnerable(true);
        transferred.setNoGravity(true);
        transferred.setSilent(true);
        transferred.setDeltaMovement(Vec3.ZERO);
        transferred.teleportTo(0.5D, 64.0D, 0.5D);
        if (transferred instanceof Mob mob) {
            mob.setNoAi(true);
            mob.setTarget(null);
        }
        return true;
    }
}
