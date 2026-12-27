package com.absolutelynotxine.pac.minecraft;

import net.minecraft.world.entity.Entity;
import net.minecraftforge.event.entity.EntityTravelToDimensionEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;

/** Prevents terminal PAC subjects from leaving Limbo; the dimension is unbounded in X/Z. */
public final class PACLimboHandler {
    @SubscribeEvent
    public void onTerminalDimensionTravel(EntityTravelToDimensionEvent event) {
        Entity entity = event.getEntity();
        if (entity.getPersistentData().getBoolean("pac_terminal_death")
                && !event.getDimension().equals(PACDimensions.LIMBO)) {
            event.setCanceled(true);
        }
    }
}
