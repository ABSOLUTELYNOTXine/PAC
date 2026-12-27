package com.absolutelynotxine.pac.minecraft;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.LivingEntity;
import net.minecraftforge.event.entity.living.LivingDeathEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

/** Handles only entities explicitly marked with persistent NBT pac_subject=true. */
public final class PACDeathHandler {
    private static final Logger LOGGER = LogManager.getLogger();

    @SubscribeEvent
    public void onLivingDeath(LivingDeathEvent event) {
        LivingEntity entity = event.getEntity();
        CompoundTag data = entity.getPersistentData();
        if (!data.getBoolean("pac_subject")
                || data.getBoolean("pac_terminal_death")
                || !(entity.level() instanceof ServerLevel currentLevel)) return;

        ServerLevel limbo = currentLevel.getServer().getLevel(PACDimensions.LIMBO);
        if (limbo == null) {
            LOGGER.error("PAC Limbo dimension is unavailable; allowing normal death for {}", entity.getUUID());
            return;
        }

        // Preserve a compact terminal record before the active shell is moved.
        data.putBoolean("pac_terminal_death", true);
        data.putLong("pac_terminal_death_world_time", currentLevel.getGameTime());
        data.putString("pac_terminal_death_dimension", currentLevel.dimension().location().toString());
        data.putString("pac_terminal_death_cause", event.getSource().getMsgId());
        data.putDouble("pac_terminal_death_x", entity.getX());
        data.putDouble("pac_terminal_death_y", entity.getY());
        data.putDouble("pac_terminal_death_z", entity.getZ());

        event.setCanceled(true);
        entity.setHealth(1.0F);
        if (!PACDimensions.transferTerminalShell(entity, limbo)) {
            data.putBoolean("pac_terminal_transfer_failed", true);
            entity.setInvulnerable(true);
            entity.setNoGravity(true);
            LOGGER.error("Could not transfer terminal PAC subject {} to Limbo", entity.getUUID());
        }
    }
}
