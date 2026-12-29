package com.absolutelynotxine.pac.minecraft;

import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;
import net.minecraft.world.level.ClipContext;

/** Proximity-based local speech with simple block-occlusion attenuation. */
public final class LocalSpeech {
    public static final double AUDIBILITY_RADIUS = 50.0D;
    private static final double RADIUS_SQUARED = AUDIBILITY_RADIUS * AUDIBILITY_RADIUS;
    private static final double MIN_AUDIBILITY = 0.05D;
    private static final double PER_BLOCK_TRANSMISSION = 0.58D;
    private static final int MAX_OCCLUDERS_TO_TRACE = 8;

    private LocalSpeech() {
    }

    /**
     * Remaining relative audibility after distance and solid-block attenuation.
     * The return value is a bounded signal-strength estimate, not physical dB.
     */
    public static double audibility(double distanceSquared, int occludingBlocks) {
        if (!Double.isFinite(distanceSquared) || distanceSquared < 0.0D
                || distanceSquared >= RADIUS_SQUARED || occludingBlocks < 0) {
            return 0.0D;
        }
        double distance = Math.sqrt(distanceSquared);
        double distanceTransmission = 1.0D - distance / AUDIBILITY_RADIUS;
        double blockTransmission = Math.pow(
                PER_BLOCK_TRANSMISSION, Math.min(occludingBlocks, MAX_OCCLUDERS_TO_TRACE)
        );
        return clamp(distanceTransmission * blockTransmission, 0.0D, 1.0D);
    }

    /** Spectators can observe the world but are not participants in local speech. */
    public static boolean canHear(double distanceSquared, int occludingBlocks, boolean spectator) {
        return !spectator && audibility(distanceSquared, occludingBlocks) >= MIN_AUDIBILITY;
    }

    /**
     * Counts solid collision surfaces along a direct sound ray. This deliberately
     * does not require sky visibility and does not inspect areas outside that ray.
     */
    public static int countOccludingBlocks(ServerLevel level, Vec3 origin, Vec3 target) {
        if (level == null || origin == null || target == null) return MAX_OCCLUDERS_TO_TRACE;

        Vec3 delta = target.subtract(origin);
        double length = delta.length();
        if (length < 1.0E-4D) return 0;

        Vec3 direction = delta.scale(1.0D / length);
        Vec3 rayStart = origin;
        int occluders = 0;
        for (int attempt = 0; attempt < MAX_OCCLUDERS_TO_TRACE; attempt++) {
            BlockHitResult hit = level.clip(new ClipContext(
                    rayStart, target, ClipContext.Block.COLLIDER,
                    ClipContext.Fluid.NONE, (Entity) null
            ));
            if (hit.getType() != HitResult.Type.BLOCK) break;

            double dominantAxis = Math.max(
                    Math.abs(direction.x),
                    Math.max(Math.abs(direction.y), Math.abs(direction.z))
            );
            if (dominantAxis < 1.0E-6D) break;
            // Advance beyond the hit block's grid cell so its entry and exit
            // faces are not counted as two separate acoustic obstructions.
            Vec3 nextStart = Vec3.atCenterOf(hit.getBlockPos())
                    .add(direction.scale(0.501D / dominantAxis));
            if (nextStart.distanceToSqr(target) >= rayStart.distanceToSqr(target)) break;
            rayStart = nextStart;
            occluders++;
        }
        return occluders;
    }

    public static int deliver(
            ServerLevel sourceLevel,
            Vec3 speakerPosition,
            String speakerLabel,
            net.minecraft.network.chat.Component utterance
    ) {
        if (sourceLevel == null || speakerPosition == null || speakerLabel == null || utterance == null) {
            return 0;
        }

        net.minecraft.network.chat.Component line =
                net.minecraft.network.chat.Component.literal("<" + speakerLabel + "> ").append(utterance);
        int delivered = 0;
        Vec3 speakerEar = speakerPosition.add(0.0D, 1.55D, 0.0D);

        for (net.minecraft.server.level.ServerPlayer player : sourceLevel.players()) {
            if (player.isSpectator()) continue;
            double distanceSquared = player.position().distanceToSqr(speakerPosition);
            if (distanceSquared > RADIUS_SQUARED) continue;

            int occluders = countOccludingBlocks(
                    sourceLevel, speakerEar, player.getEyePosition()
            );
            if (!canHear(distanceSquared, occluders, player.isSpectator())) continue;

            player.sendSystemMessage(line);
            delivered++;
        }
        return delivered;
    }

    /** Delivers a directed reply only to the player currently in face-to-face range. */
    public static int deliverTo(
            ServerLevel sourceLevel,
            net.minecraft.server.level.ServerPlayer player,
            Vec3 speakerPosition,
            String speakerLabel,
            net.minecraft.network.chat.Component utterance
    ) {
        if (sourceLevel == null || player == null || speakerPosition == null
                || speakerLabel == null || utterance == null || player.isSpectator()
                || player.level() != sourceLevel) {
            return 0;
        }
        double distanceSquared = player.position().distanceToSqr(speakerPosition);
        if (!PACSocialContact.inRange(distanceSquared)) return 0;
        int occluders = countOccludingBlocks(
                sourceLevel, speakerPosition.add(0.0D, 1.55D, 0.0D), player.getEyePosition()
        );
        if (occluders > 0) return 0;
        player.sendSystemMessage(net.minecraft.network.chat.Component.literal(
                "<" + speakerLabel + "> ").append(utterance));
        return 1;
    }

    private static double clamp(double value, double min, double max) {
        return Math.max(min, Math.min(max, value));
    }
}
