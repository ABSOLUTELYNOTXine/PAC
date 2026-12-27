package com.absolutelynotxine.pac.minecraft;

import net.minecraft.server.level.ServerPlayer;
import net.minecraftforge.event.ServerChatEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;

/** Lets nearby PAC subjects perceive the player's local spoken chat. */
public final class PACSpeechEvents {
    @SubscribeEvent
    public void onServerChat(ServerChatEvent event) {
        ServerPlayer player = event.getPlayer();
        PACSpeechNetwork.receivePlayerChat(player, event.getRawText());
    }
}
