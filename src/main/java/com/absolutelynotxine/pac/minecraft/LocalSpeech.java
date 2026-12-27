package com.absolutelynotxine.pac.minecraft;

import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.phys.Vec3;

/** Server-side local text speech; this is not global chat or positional audio. */
public final class LocalSpeech {
    public static final double AUDIBILITY_RADIUS = 50.0D;
    private static final double RADIUS_SQUARED = AUDIBILITY_RADIUS * AUDIBILITY_RADIUS;

    private LocalSpeech() {
    }

    /** Pure recipient rule, separately testable from the Minecraft server adapter. */
    public static boolean canHear(double distanceSquared, boolean openAir) {
        return canHear(distanceSquared, openAir, false);
    }

    /** Spectators are observers, not participants in the subjects' social world. */
    public static boolean canHear(double distanceSquared, boolean openAir, boolean spectator) {
        return !spectator && openAir && distanceSquared >= 0.0D && distanceSquared <= RADIUS_SQUARED;
    }

    public static int deliver(
            ServerLevel sourceLevel,
            Vec3 speakerPosition,
            String speakerLabel,
            Component utterance
    ) {
        if (sourceLevel == null || speakerPosition == null || speakerLabel == null || utterance == null) {
            return 0;
        }

        Component line = Component.literal("<" + speakerLabel + "> ").append(utterance);
        boolean limbo = sourceLevel.dimension().equals(PACDimensions.LIMBO);
        int delivered = 0;

        for (ServerPlayer player : sourceLevel.players()) {
            if (player.isSpectator()) {
                continue;
            }
            if (player.position().distanceToSqr(speakerPosition) > RADIUS_SQUARED) {
                continue;
            }
            boolean openAir = limbo || sourceLevel.canSeeSky(player.blockPosition());
            if (!canHear(player.position().distanceToSqr(speakerPosition), openAir, player.isSpectator())) {
                continue;
            }
            player.sendSystemMessage(line);
            delivered++;
        }
        return delivered;
    }
}
