package com.absolutelynotxine.pac.minecraft;

import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.phys.Vec3;

/** Server-side local text speech; this is not global chat or positional audio. */
public final class LocalSpeech {
    public static final double AUDIBILITY_RADIUS = 50.0D;
    private static final double RADIUS_SQUARED = AUDIBILITY_RADIUS * AUDIBILITY_RADIUS;

    private LocalSpeech() { }

    /**
     * Delivers only to players in the same level, within 50 blocks, who can
     * see the sky from their current block position. Underground listeners
     * receive nothing.
     */
    public static int deliver(ServerLevel sourceLevel, Vec3 speakerPosition,
                              String speakerLabel, Component utterance) {
        if (sourceLevel == null || speakerPosition == null || speakerLabel == null || utterance == null)
            return 0;
        Component line = Component.literal("<" + speakerLabel + "> ").append(utterance);
        int delivered = 0;
        for (ServerPlayer player : sourceLevel.players()) {
            if (player.position().distanceToSqr(speakerPosition) > RADIUS_SQUARED) continue;
            if (!sourceLevel.canSeeSky(player.blockPosition())) continue;
            player.sendSystemMessage(line);
            delivered++;
        }
        return delivered;
    }
}
