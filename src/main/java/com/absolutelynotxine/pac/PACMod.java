package com.absolutelynotxine.pac;

import com.absolutelynotxine.pac.minecraft.PACDeathHandler;
import com.absolutelynotxine.pac.minecraft.PACEntities;
import com.absolutelynotxine.pac.minecraft.PACLimboArchitecture;
import com.absolutelynotxine.pac.minecraft.PACLimboHandler;
import com.absolutelynotxine.pac.minecraft.PACMenus;
import com.absolutelynotxine.pac.minecraft.PACSpeechEvents;
import net.minecraftforge.common.MinecraftForge;
import net.minecraftforge.eventbus.api.IEventBus;
import net.minecraftforge.fml.javafmlmod.FMLJavaModLoadingContext;
import net.minecraftforge.fml.common.Mod;

@Mod(PACMod.MOD_ID)
public final class PACMod {
    public static final String MOD_ID = "pac";

    public PACMod() {
        IEventBus modBus = FMLJavaModLoadingContext.get().getModEventBus();
        PACEntities.ENTITY_TYPES.register(modBus);
        PACMenus.MENUS.register(modBus);
        modBus.addListener(PACEntities::registerAttributes);

        MinecraftForge.EVENT_BUS.register(new PACDeathHandler());
        MinecraftForge.EVENT_BUS.register(new PACLimboHandler());
        MinecraftForge.EVENT_BUS.register(new PACLimboArchitecture());
        MinecraftForge.EVENT_BUS.register(new PACSpeechEvents());
    }
}
