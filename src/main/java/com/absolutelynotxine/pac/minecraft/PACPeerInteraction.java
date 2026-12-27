package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.communication.SpeechAct;
import com.absolutelynotxine.pac.communication.SpeechMessage;
import com.absolutelynotxine.pac.core.Relationship;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.phys.AABB;

import java.util.UUID;

/**
 * Low-frequency peer-initiated conversation. One UUID-ordered participant
 * opens a directed exchange; the receiver may answer once. Each relationship
 * has its own persisted cooldown, so five subjects do not create a chat loop.
 */
public final class PACPeerInteraction {
    private static final double SPEECH_RADIUS = 24.0D;
    private static final long PER_PEER_COOLDOWN_TICKS = 600L;
    private static final int DECISION_INTERVAL_TICKS = 20;

    private PACPeerInteraction() {
    }

    public static void tick(PACSubjectEntity subject, ServerLevel level) {
        if (subject == null || level == null || !subject.isAlive()
                || subject.tickCount % DECISION_INTERVAL_TICKS != 0) {
            return;
        }

        PACSubjectEntity peer = nearestAudiblePeer(subject, level);
        if (peer == null || !shouldInitiate(subject.getUUID(), peer.getUUID())) {
            return;
        }

        long now = level.getGameTime();
        long previous = subject.lastPeerConversationAt(peer.getUUID());
        if (!cooldownElapsed(now, previous)) {
            return;
        }

        Relationship relationship = subject.mind().relationshipWith(peer.getUUID());
        String content = relationship.familiarity() >= 0.35D
                ? "Снова встретились. Я помню, что мы уже общались."
                : "Привет. Я заметил тебя рядом и решил поздороваться.";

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
        }
    }

    public static boolean shouldInitiate(UUID initiatorId, UUID recipientId) {
        return initiatorId != null && recipientId != null
                && initiatorId.compareTo(recipientId) < 0;
    }

    public static boolean cooldownElapsed(long now, long previous) {
        return previous <= 0L || (now >= previous && now - previous >= PER_PEER_COOLDOWN_TICKS);
    }

    private static PACSubjectEntity nearestAudiblePeer(PACSubjectEntity subject, ServerLevel level) {
        AABB area = subject.getBoundingBox().inflate(SPEECH_RADIUS);
        PACSubjectEntity nearest = null;
        double nearestDistance = Double.MAX_VALUE;
        for (PACSubjectEntity candidate : level.getEntitiesOfClass(
                PACSubjectEntity.class,
                area,
                other -> other != subject && other.isAlive() && !other.isRemoved()
                        && shouldInitiate(subject.getUUID(), other.getUUID())
                        && cooldownElapsed(level.getGameTime(),
                        subject.lastPeerConversationAt(other.getUUID()))
        )) {
            double distance = subject.distanceToSqr(candidate);
            if (distance > SPEECH_RADIUS * SPEECH_RADIUS) continue;
            int occluders = LocalSpeech.countOccludingBlocks(
                    level, subject.getEyePosition(), candidate.getEyePosition()
            );
            if (!LocalSpeech.canHear(distance, occluders, false)) continue;
            if (distance < nearestDistance) {
                nearest = candidate;
                nearestDistance = distance;
            }
        }
        return nearest;
    }
}
