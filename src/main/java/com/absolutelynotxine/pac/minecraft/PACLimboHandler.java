package com.absolutelynotxine.pac.minecraft;

import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.phys.Vec3;
import net.minecraftforge.event.entity.EntityTravelToDimensionEvent;
import net.minecraftforge.event.entity.living.LivingEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;

/** Keeps Limbo finite and preserves active movement after living-world death. */
public final class PACLimboHandler {
    private static final double MIN_X = -61.0D;
    private static final double MAX_X = 61.0D;
    private static final double MIN_Z = -61.0D;
    private static final double MAX_Z = 61.0D;
    private static final double FLOOR_FEET_Y = 1.0D;
    private static final double CEILING_FEET_Y = 12.0D;

    @SubscribeEvent
    public void onTerminalDimensionTravel(EntityTravelToDimensionEvent event) {
        Entity entity = event.getEntity();
        if (!entity.getPersistentData().getBoolean("pac_terminal_death")) {
            return;
        }
        if (!event.getDimension().equals(PACDimensions.LIMBO)) {
            event.setCanceled(true);
        }
    }

    @SubscribeEvent
    public void keepLimboResidentsInside(LivingEvent.LivingTickEvent event) {
        LivingEntity subject = event.getEntity();
        if (!subject.getPersistentData().getBoolean("pac_subject")
                || !(subject.level() instanceof ServerLevel level)
                || !level.dimension().equals(PACDimensions.LIMBO)) {
            return;
        }

        double oldX = subject.getX();
        double oldY = subject.getY();
        double oldZ = subject.getZ();

        double x = clamp(oldX, MIN_X, MAX_X);
        double z = clamp(oldZ, MIN_Z, MAX_Z);
        double y = clamp(oldY, FLOOR_FEET_Y, CEILING_FEET_Y);

        boolean changedX = x != oldX;
        boolean changedY = y != oldY;
        boolean changedZ = z != oldZ;

        if (changedX || changedY || changedZ) {
            subject.teleportTo(x, y, z);
            Vec3 motion = subject.getDeltaMovement();
            subject.setDeltaMovement(
                    changedX ? 0.0D : motion.x,
                    changedY ? 0.0D : motion.y,
                    changedZ ? 0.0D : motion.z
            );
        }
    }

    private static double clamp(double value, double min, double max) {
        return Math.max(min, Math.min(max, value));
    }
}
