package com.absolutelynotxine.pac.client;

import com.absolutelynotxine.pac.PACMod;
import com.absolutelynotxine.pac.minecraft.PACMenus;
import net.minecraft.client.gui.screens.MenuScreens;
import net.minecraftforge.api.distmarker.Dist;
import net.minecraftforge.eventbus.api.SubscribeEvent;
import net.minecraftforge.fml.common.Mod;
import net.minecraftforge.fml.event.lifecycle.FMLClientSetupEvent;

/** Client-only screen registration kept out of the dedicated server class path. */
@Mod.EventBusSubscriber(modid = PACMod.MOD_ID, bus = Mod.EventBusSubscriber.Bus.MOD, value = Dist.CLIENT)
public final class PACClientModEvents {
    private PACClientModEvents() {
    }

    @SubscribeEvent
    public static void onClientSetup(FMLClientSetupEvent event) {
        event.enqueueWork(() ->
                MenuScreens.register(PACMenus.SUBJECT_CRAFTING.get(), PACCraftingScreen::new));
    }
}
