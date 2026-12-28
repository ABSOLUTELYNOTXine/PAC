package com.absolutelynotxine.pac.minecraft;

import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraftforge.event.ServerChatEvent;
import net.minecraftforge.event.entity.EntityJoinLevelEvent;
import net.minecraftforge.event.entity.EntityLeaveLevelEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;

/** Registers per-subject sensory listeners and routes local player chat. */
public final class PACSpeechEvents {
    @SubscribeEvent
    public void onEntityJoinLevel(EntityJoinLevelEvent event) {
        if (event.getEntity() instanceof PACSubjectEntity subject
                && event.getLevel() instanceof ServerLevel level) {
            subject.registerAuditoryListener(level);
        }
    }

    @SubscribeEvent
    public void onEntityLeaveLevel(EntityLeaveLevelEvent event) {
        if (event.getEntity() instanceof PACSubjectEntity subject
                && event.getLevel() instanceof ServerLevel level) {
            subject.unregisterAuditoryListener(level);
        }
    }

    @SubscribeEvent
    public void onServerChat(ServerChatEvent event) {
        ServerPlayer player = event.getPlayer();
        PACSpeechNetwork.receivePlayerChat(player, event.getRawText());
    }
}
