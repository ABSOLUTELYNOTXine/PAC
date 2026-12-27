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

    /** Pure recipient rule, separately testable from the Minecraft server adapter. */
    public static boolean canHear(double distanceSquared, boolean canSeeSky) {
        return canSeeSky && distanceSquared >= 0.0D && distanceSquared <= RADIUS_SQUARED;
    }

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
            double distanceSquared = player.position().distanceToSqr(speakerPosition);
            boolean openAir = sourceLevel.canSeeSky(player.blockPosition());
            if (!canHear(distanceSquared, openAir)) continue;
            player.sendSystemMessage(line);
            delivered++;
        }
        return delivered;
    }
}
