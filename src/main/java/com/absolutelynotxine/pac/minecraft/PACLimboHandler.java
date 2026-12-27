package com.absolutelynotxine.pac.minecraft;

import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LivingEntity;
import net.minecraftforge.event.entity.EntityTravelToDimensionEvent;
import net.minecraftforge.event.entity.living.LivingEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;

/** Prevents terminal PAC subjects from leaving Limbo; the dimension is unbounded in X/Z. */
public final class PACLimboHandler {
    public static boolean shouldProtectSubject(boolean pacSubject, boolean inLimbo) {
        return pacSubject && inLimbo;
    }

    /**
     * Any PAC subject resident in Limbo is immune to ordinary damage. Commands
     * such as /kill remove entities directly and remain the explicit exception.
     */
    @SubscribeEvent
    public void protectLimboResidents(LivingEvent.LivingTickEvent event) {
        LivingEntity subject = event.getEntity();
        if (!shouldProtectSubject(
                subject.getPersistentData().getBoolean("pac_subject"),
                subject.level().dimension().equals(PACDimensions.LIMBO))) {
            return;
        }
        subject.getPersistentData().putBoolean("pac_limbo_resident", true);
        if (!subject.isInvulnerable()) {
            subject.setInvulnerable(true);
        }
    }

    @SubscribeEvent
    public void onTerminalDimensionTravel(EntityTravelToDimensionEvent event) {
        Entity entity = event.getEntity();
        if (entity.getPersistentData().getBoolean("pac_terminal_death")
                && !event.getDimension().equals(PACDimensions.LIMBO)) {
            event.setCanceled(true);
        }
    }
}
