package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.core.Experience;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.level.gameevent.EntityPositionSource;
import net.minecraft.world.level.gameevent.GameEvent;
import net.minecraft.world.level.gameevent.GameEventListener;
import net.minecraft.world.level.gameevent.PositionSource;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.phys.Vec3;

import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.UUID;

/**
 * Server-side auditory-event perception for one PAC subject.
 *
 * Minecraft's server exposes selected world actions as GameEvents, not as
 * raw speaker waveforms. This channel therefore provides grounded cues for
 * footsteps, swimming, splashes, impacts, interactions and other registered
 * events. It is not a complete microphone or a replacement for speech text.
 */
public final class PACAuralPerception {
    public static final int LISTENER_RADIUS = 16;
    private static final int MAX_RECENT_EVENT_KEYS = 64;

    private PACAuralPerception() {
    }

    /** Maps registered Minecraft event names to bounded, reusable concepts. */
    public static String categoryFor(String eventName) {
        if (eventName == null || eventName.isBlank()) return null;
        String path = eventName.strip().toLowerCase(Locale.ROOT);
        int separator = path.lastIndexOf(':');
        if (separator >= 0) path = path.substring(separator + 1);

        return switch (path) {
            case "step" -> "movement";
            case "swim", "splash" -> "water_movement";
            case "hit_ground", "projectile_land" -> "impact";
            case "entity_damage" -> "damage";
            case "entity_die" -> "death";
            case "entity_roar", "shriek" -> "vocalization";
            case "explode", "prime_fuse", "lightning_strike" -> "hazard";
            case "block_place", "block_destroy", "block_change" -> "construction";
            case "block_open", "block_close", "container_open", "container_close" -> "container";
            case "block_activate", "entity_interact", "item_interact_start",
                    "item_interact_finish", "equip", "shear" -> "interaction";
            case "projectile_shoot" -> "projectile";
            case "eat", "drink" -> "consumption";
            case "note_block_play", "instrument_play", "jukebox_play",
                    "jukebox_stop_play" -> "music";
            case "teleport", "entity_mount", "entity_dismount", "elytra_glide", "flap" -> "movement";
            case "fluid_place", "fluid_pickup" -> "fluid_interaction";
            default -> null;
        };
    }

    /** Relative direction as heard from the subject's current head orientation. */
    public static String bearing(Vec3 listenerPosition, Vec3 sourcePosition, float headYawDegrees) {
        if (listenerPosition == null || sourcePosition == null
                || !Double.isFinite(headYawDegrees)) return "unknown";

        Vec3 delta = sourcePosition.subtract(listenerPosition);
        double horizontal = delta.horizontalDistance();
        if (Math.abs(delta.y) > 1.0D && Math.abs(delta.y) > horizontal * 0.70D) {
            return delta.y > 0.0D ? "above" : "below";
        }
        if (horizontal < 1.0E-6D) return "nearby";

        double targetYaw = Math.toDegrees(Math.atan2(-delta.x, delta.z));
        double relativeYaw = wrapDegrees(targetYaw - headYawDegrees);
        if (Math.abs(relativeYaw) < 45.0D) return "front";
        if (Math.abs(relativeYaw) >= 135.0D) return "behind";
        return relativeYaw > 0.0D ? "left" : "right";
    }

    /** A bounded audibility estimate using distance and solid-block occlusion. */
    public static double signalStrength(double distance, int occludingBlocks, double radius) {
        if (!Double.isFinite(distance) || !Double.isFinite(radius)
                || distance < 0.0D || radius <= 0.0D || distance >= radius
                || occludingBlocks < 0) return 0.0D;
        double distanceFactor = 1.0D - distance / radius;
        double obstructionFactor = Math.pow(0.58D, Math.min(8, occludingBlocks));
        return clamp(distanceFactor * obstructionFactor, 0.0D, 1.0D);
    }

    public static String rangeBand(double distance) {
        if (!Double.isFinite(distance) || distance < 0.0D) return "unknown";
        if (distance < 5.0D) return "near";
        if (distance < 10.0D) return "mid";
        return "far";
    }

    private static int cooldownFor(String category) {
        return switch (category) {
            case "movement", "water_movement" -> 6;
            case "impact", "interaction", "consumption" -> 10;
            default -> 20;
        };
    }

    private static double urgencyFor(String category) {
        return switch (category) {
            case "damage", "death", "hazard" -> 0.85D;
            case "vocalization", "projectile", "impact" -> 0.55D;
            default -> 0.18D;
        };
    }

    private static double wrapDegrees(double degrees) {
        double wrapped = degrees % 360.0D;
        if (wrapped >= 180.0D) wrapped -= 360.0D;
        if (wrapped < -180.0D) wrapped += 360.0D;
        return wrapped;
    }

    private static double clamp(double value, double minimum, double maximum) {
        return Math.max(minimum, Math.min(maximum, value));
    }

    public static final class Listener implements GameEventListener {
        private final PACSubjectEntity subject;
        private final PositionSource positionSource;
        private final LinkedHashMap<String, Long> recentEvents = new LinkedHashMap<>();

        public Listener(PACSubjectEntity subject) {
            this.subject = subject;
            this.positionSource = new EntityPositionSource(subject, subject.getEyeHeight());
        }

        @Override
        public PositionSource getListenerSource() {
            return positionSource;
        }

        @Override
        public int getListenerRadius() {
            return LISTENER_RADIUS;
        }

        @Override
        public DeliveryMode getDeliveryMode() {
            return DeliveryMode.BY_DISTANCE;
        }

        @Override
        public boolean handleGameEvent(
                ServerLevel level,
                GameEvent event,
                GameEvent.Context context,
                Vec3 eventPosition
        ) {
            if (subject == null || event == null || context == null || eventPosition == null
                    || level == null || subject.level() != level
                    || subject.isRemoved() || !subject.isAlive()) {
                return false;
            }

            String category = categoryFor(event.getName());
            if (category == null) return false;

            Entity sourceEntity = context.sourceEntity();
            if (sourceEntity == subject) return false;

            Vec3 listenerPosition = subject.getEyePosition();
            double distance = Math.sqrt(listenerPosition.distanceToSqr(eventPosition));
            int occluders = LocalSpeech.countOccludingBlocks(level, eventPosition, listenerPosition);
            double strength = signalStrength(distance, occluders, LISTENER_RADIUS);
            if (strength < 0.06D) return false;

            long now = level.getGameTime();
            String sourceKey;
            String sourceLabel;
            UUID relatedSubject = null;
            if (sourceEntity != null) {
                relatedSubject = sourceEntity.getUUID();
                sourceKey = "entity:" + relatedSubject;
                sourceLabel = safeLabel(sourceEntity.getName().getString());
            } else if (context.affectedState() != null) {
                BlockPos position = BlockPos.containing(eventPosition);
                sourceKey = "block:" + position.asLong();
                sourceLabel = BuiltInRegistries.BLOCK.getKey(context.affectedState().getBlock()).toString();
            } else {
                BlockPos position = BlockPos.containing(eventPosition);
                sourceKey = "location:" + position.asLong();
                sourceLabel = "nearby_source";
            }

            String eventKey = event.getName() + "|" + sourceKey;
            Long previous = recentEvents.get(eventKey);
            if (previous != null && now >= previous && now - previous < cooldownFor(category)) {
                return false;
            }
            recentEvents.put(eventKey, now);
            while (recentEvents.size() > MAX_RECENT_EVENT_KEYS) {
                Iterator<Map.Entry<String, Long>> iterator = recentEvents.entrySet().iterator();
                if (!iterator.hasNext()) break;
                iterator.next();
                iterator.remove();
            }

            String direction = bearing(listenerPosition, eventPosition, subject.getYHeadRot());
            String range = rangeBand(distance);
            String eventName = safeLabel(event.getName());
            String concept = "heard_game_event:" + category + ":" + eventName
                    + ":source=" + sourceLabel + ":bearing=" + direction + ":range=" + range;
            String noveltyPrefix = "heard_game_event:" + category + ":";
            boolean newCategory = !subject.mind().hasExperienceConceptPrefix(
                    Experience.Kind.PERCEPTION, noveltyPrefix);
            double confidence = clamp(0.55D + strength * 0.35D, 0.55D, 0.90D);

            subject.mind().experience(new Experience(
                    now,
                    Experience.Kind.PERCEPTION,
                    concept,
                    relatedSubject,
                    Map.of(
                            "novelty", newCategory ? 0.70D : 0.28D,
                            "personal_relevance", 0.48D,
                            "urgency", urgencyFor(category),
                            "reliability", confidence,
                            "audibility", strength,
                            "distance", distance,
                            "occluding_blocks", (double) occluders
                    )
            ));
            subject.mind().recordWorldRelation(
                    sourceKey,
                    "emitted_game_event",
                    category,
                    true,
                    confidence,
                    "direct_server_game_event",
                    now
            );
            subject.onAuditoryCue(eventPosition, now);
            return true;
        }

        private static String safeLabel(String value) {
            if (value == null) return "unknown";
            String clean = value.replaceAll("[\\p{Cntrl}]", " ").replaceAll("\\s+", " ").strip();
            if (clean.isBlank()) return "unknown";
            return clean.length() <= 48 ? clean : clean.substring(0, 45) + "...";
        }
    }
}
