package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.communication.SpeechAct;
import com.absolutelynotxine.pac.communication.SpeechMessage;
import com.absolutelynotxine.pac.core.Relationship;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.util.Map;
import java.util.UUID;
import java.util.WeakHashMap;

/**
 * Face-to-face peer conversation with pairwise and world-wide cooldowns.
 * A peer must be seen, close, mutually facing and reachable before anyone speaks.
 */
public final class PACPeerInteraction {
    private static final double SPEECH_RADIUS = PACSocialContact.MAX_DISTANCE;
    private static final long PER_PEER_COOLDOWN_TICKS = 600L;
    private static final long GLOBAL_COOLDOWN_TICKS = 100L;
    private static final int DECISION_INTERVAL_TICKS = 20;
    private static final Map<ServerLevel, Long> LAST_GLOBAL_UTTERANCE = new WeakHashMap<>();

    private PACPeerInteraction() {
    }

    public static void tick(PACSubjectEntity subject, ServerLevel level) {
        if (subject == null || level == null || !subject.isAlive()
                || subject.tickCount % DECISION_INTERVAL_TICKS != 0) {
            return;
        }

        PACSubjectEntity peer = nearestVisiblePeer(subject, level);
        if (peer == null) return;

        // Establish visual attention first. Speech is a later action, not a
        // broadcast emitted while the participants are facing away.
        subject.getLookControl().setLookAt(peer, 7.0F, 4.0F);
        peer.getLookControl().setLookAt(subject, 7.0F, 4.0F);
        if (!hasMutualContact(subject, peer)) return;
        if (!shouldInitiate(subject.getUUID(), peer.getUUID())) return;

        long now = level.getGameTime();
        long previous = subject.lastPeerConversationAt(peer.getUUID());
        if (!cooldownElapsed(now, previous) || !globalCooldownElapsed(level, now)) return;

        Relationship relationship = subject.mind().relationshipWith(peer.getUUID());
        String content = relationship.familiarity() >= 0.35D
                ? "Hey " + peer.getDisplayName().getString() + ". What have you been up to?"
                : "Hey " + peer.getDisplayName().getString() + ". How is it going?";

        SpeechMessage greeting = SpeechMessage.create(
                subject.getUUID(),
                subject.getDisplayName().getString(),
                peer.getUUID(),
                SpeechAct.GREETING,
                content,
                now
        );
        int delivered = PACSpeechNetwork.speak(level, subject, subject.mind(), greeting);
        if (delivered > 0) {
            subject.markPeerConversationAt(peer.getUUID(), now);
            peer.markPeerConversationAt(subject.getUUID(), now);
            LAST_GLOBAL_UTTERANCE.put(level, now);
        }
    }

    public static boolean shouldInitiate(UUID initiatorId, UUID recipientId) {
        return initiatorId != null && recipientId != null
                && initiatorId.compareTo(recipientId) < 0;
    }

    public static boolean cooldownElapsed(long now, long previous) {
        return previous <= 0L || (now >= previous && now - previous >= PER_PEER_COOLDOWN_TICKS);
    }

    public static boolean globalCooldownElapsed(long now, long previous) {
        return previous <= 0L || (now >= previous && now - previous >= GLOBAL_COOLDOWN_TICKS);
    }

    private static boolean globalCooldownElapsed(ServerLevel level, long now) {
        Long previous = LAST_GLOBAL_UTTERANCE.get(level);
        return previous == null || (now >= previous && now - previous >= GLOBAL_COOLDOWN_TICKS);
    }

    private static PACSubjectEntity nearestVisiblePeer(PACSubjectEntity subject, ServerLevel level) {
        AABB area = subject.getBoundingBox().inflate(SPEECH_RADIUS);
        PACSubjectEntity nearest = null;
        double nearestDistance = Double.MAX_VALUE;
        for (PACSubjectEntity candidate : level.getEntitiesOfClass(
                PACSubjectEntity.class,
                area,
                other -> other != subject && other.isAlive() && !other.isRemoved()
        )) {
            double distance = subject.distanceToSqr(candidate);
            if (distance > (SPEECH_RADIUS + 1.0D) * (SPEECH_RADIUS + 1.0D)
                    || !PACPerspective.hasClearLineOfSight(level, subject, candidate.getEyePosition())) {
                continue;
            }
            if (distance < nearestDistance) {
                nearest = candidate;
                nearestDistance = distance;
            }
        }
        return nearest;
    }

    private static boolean hasMutualContact(PACSubjectEntity first, PACSubjectEntity second) {
        if (first == null || second == null || first.level() != second.level()) return false;
        Vec3 firstToSecond = second.getEyePosition().subtract(first.getEyePosition()).normalize();
        Vec3 secondToFirst = first.getEyePosition().subtract(second.getEyePosition()).normalize();
        Vec3 firstLook = Vec3.directionFromRotation(first.getXRot(), first.getYHeadRot()).normalize();
        Vec3 secondLook = Vec3.directionFromRotation(second.getXRot(), second.getYHeadRot()).normalize();
        double distanceSquared = first.distanceToSqr(second);
        boolean clearSight = PACPerspective.hasClearLineOfSight(first.level(), first, second.getEyePosition())
                && PACPerspective.hasClearLineOfSight(second.level(), second, first.getEyePosition());
        return PACSocialContact.canSpeak(distanceSquared, firstLook.dot(firstToSecond), clearSight)
                && PACSocialContact.isFacing(secondLook.dot(secondToFirst));
    }
}
