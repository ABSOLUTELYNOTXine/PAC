package com.absolutelynotxine.pac.minecraft;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.LivingEntity;
import net.minecraftforge.event.entity.living.LivingDeathEvent;
import net.minecraftforge.event.entity.living.LivingHurtEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

/**
 * Moves a PAC subject to Limbo before lethal damage is applied.
 *
 * LivingDeathEvent is too late for a dimension transfer: vanilla has already
 * crossed the death boundary by then. LivingHurtEvent runs after damage
 * mitigation but before health is reduced, which lets the transfer happen
 * while the original entity is still alive.
 */
public final class PACDeathHandler {
    private static final Logger LOGGER = LogManager.getLogger();

    @SubscribeEvent
    public void onLivingHurt(LivingHurtEvent event) {
        LivingEntity entity = event.getEntity();
        if (!(entity.level() instanceof ServerLevel currentLevel)) return;

        CompoundTag data = entity.getPersistentData();
        boolean inLimbo = currentLevel.dimension().equals(PACDimensions.LIMBO);
        if (!PACDeathTransferPolicy.shouldTransfer(
                data.getBoolean("pac_subject"),
                data.getBoolean("pac_terminal_death"),
                data.getBoolean("pac_limbo_transfer_failed"),
                inLimbo,
                entity.getHealth(),
                event.getAmount())) {
            return;
        }

        ServerLevel limbo = currentLevel.getServer().getLevel(PACDimensions.LIMBO);
        if (limbo == null) {
            data.putBoolean("pac_limbo_transfer_failed", true);
            LOGGER.error("PAC Limbo is unavailable for subject {}; lethal damage will proceed",
                    entity.getUUID());
            return;
        }

        data.putLong("pac_terminal_death_world_time", currentLevel.getGameTime());
        data.putString("pac_terminal_death_dimension", currentLevel.dimension().location().toString());
        data.putString("pac_terminal_death_cause", event.getSource().getMsgId());
        data.putDouble("pac_terminal_death_x", entity.getX());
        data.putDouble("pac_terminal_death_y", entity.getY());
        data.putDouble("pac_terminal_death_z", entity.getZ());

        if (PACDimensions.transferTerminalShell(entity, limbo)) {
            // ForgeHooks.onLivingHurt returns zero for a cancelled event, so the
            // lethal hit is not applied to the entity after it has transferred.
            event.setCanceled(true);
            data.remove("pac_limbo_transfer_failed");
            LOGGER.info("Terminal PAC subject {} transferred to Limbo", entity.getUUID());
            return;
        }

        // Do not restore health to one and retry on every subsequent hit.
        // A failed transfer must allow one ordinary, real death.
        data.putBoolean("pac_limbo_transfer_failed", true);
        data.remove("pac_terminal_death");
        data.remove("pac_limbo_resident");
        LOGGER.error("Could not transfer PAC subject {} to Limbo; allowing lethal damage",
                entity.getUUID());
    }

    /**
     * Limbo residents are protected from ordinary damage even if another
     * damage source bypasses the normal invulnerability check. /kill removes
     * the entity directly and remains the deliberate administrative exception.
     */
    @SubscribeEvent
    public void onLivingDeath(LivingDeathEvent event) {
        LivingEntity entity = event.getEntity();
        if (!entity.getPersistentData().getBoolean("pac_subject")
                || !(entity.level() instanceof ServerLevel level)
                || !level.dimension().equals(PACDimensions.LIMBO)) {
            return;
        }

        entity.setHealth(Math.max(1.0F, entity.getHealth()));
        entity.setInvulnerable(true);
        entity.getPersistentData().putBoolean("pac_limbo_resident", true);
        event.setCanceled(true);
    }
}
