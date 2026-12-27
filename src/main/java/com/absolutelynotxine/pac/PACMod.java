package com.absolutelynotxine.pac;

import com.absolutelynotxine.pac.minecraft.PACDeathHandler;
import com.absolutelynotxine.pac.minecraft.PACSpeechEvents;
import net.minecraftforge.common.MinecraftForge;
import net.minecraftforge.fml.common.Mod;

@Mod(PACMod.MOD_ID)
public final class PACMod {
    public static final String MOD_ID = "pac";

    public PACMod() {
        MinecraftForge.EVENT_BUS.register(new PACDeathHandler());
        MinecraftForge.EVENT_BUS.register(new PACSpeechEvents());
    }
}
