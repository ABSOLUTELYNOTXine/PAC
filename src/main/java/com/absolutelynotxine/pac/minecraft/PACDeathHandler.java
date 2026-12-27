package com.absolutelynotxine.pac.minecraft;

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
        if (!entity.getPersistentData().getBoolean("pac_subject")
                || entity.getPersistentData().getBoolean("pac_terminal_death")
                || !(entity.level() instanceof ServerLevel currentLevel)) return;

        ServerLevel limbo = currentLevel.getServer().getLevel(PACDimensions.LIMBO);
        if (limbo == null) {
            LOGGER.error("PAC Limbo dimension is unavailable; allowing normal death for {}", entity.getUUID());
            return;
        }

        event.setCanceled(true);
        entity.setHealth(1.0F);
        if (!PACDimensions.transferTerminalShell(entity, limbo)) {
            entity.getPersistentData().putBoolean("pac_terminal_death", true);
            entity.setInvulnerable(true);
            entity.setNoGravity(true);
            LOGGER.error("Could not transfer terminal PAC subject {} to Limbo", entity.getUUID());
        }
    }
}
