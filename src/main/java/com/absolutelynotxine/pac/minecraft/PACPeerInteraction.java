package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.communication.SpeechAct;
import com.absolutelynotxine.pac.communication.SpeechMessage;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.util.UUID;
import java.util.Map;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;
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
    private static final Logger LOGGER = LogManager.getLogger();

    private PACPeerInteraction() {
    }

    public static void tick(PACSubjectEntity subject, ServerLevel level) {
        if (subject == null || level == null || !subject.isAlive()
                || subject.tickCount % DECISION_INTERVAL_TICKS != 0
                || subject.hasPendingConversationContact()
                || PACLanguageRuntime.isSubjectBusy(subject.getUUID())) {
            return;
        }

        PACSubjectEntity peer = nearestVisiblePeer(subject, level);
        ServerPlayer player = currentlyVisiblePlayer(subject, level);
        double peerDistance = peer == null ? Double.MAX_VALUE : subject.distanceToSqr(peer);
        double playerDistance = player == null ? Double.MAX_VALUE : subject.distanceToSqr(player);

        // The nearest face-to-face contact gets attention. A nearby player is
        // not ignored merely because another PAC subject also happens to exist.
        if (player != null && playerDistance <= peerDistance) {
            subject.getLookControl().setLookAt(player, 7.0F, 4.0F);
            if (hasMutualContact(subject, player)) {
                tickPlayerInitiative(subject, level, player);
            }
            return;
        }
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

        // Consume cooldowns when generation starts. A [SILENCE] decision is
        // a valid social outcome and must not be retried on every tick.
        subject.markPeerConversationAt(peer.getUUID(), now);
        peer.markPeerConversationAt(subject.getUUID(), now);
        LAST_GLOBAL_UTTERANCE.put(level, now);
        java.util.UUID subjectId = subject.getUUID();
        java.util.UUID peerId = peer.getUUID();
        PACLanguageRuntime.generateInitiativeTurn(subject, peer).whenComplete((turn, failure) ->
                level.getServer().execute(() -> {
                    if (failure != null) {
                        long retryAt = retryAfterFailedGeneration(level.getGameTime());
                        if (!subject.isRemoved()) subject.markPeerConversationAt(peerId, retryAt);
                        if (!peer.isRemoved()) peer.markPeerConversationAt(subjectId, retryAt);
                        LAST_GLOBAL_UTTERANCE.put(level, level.getGameTime());
                        LOGGER.warn("PAC proactive language generation failed for subject {}: {}",
                                subjectId, rootMessage(failure), failure);
                        return;
                    }
                    if (turn == null || subject.isRemoved() || !subject.isAlive()
                            || subject.level() != level) {
                        return;
                    }
                    PACSpeechNetwork.applyIntentionReview(subject, peerId, turn, level);
                    PACSpeechNetwork.rememberUnmappedIntent(subject, peerId, turn, level);
                    if (peer.isRemoved() || !peer.isAlive()
                            || peer.level() != level
                            || !PACSpeechNetwork.hasMutualContact(subject, peer)) {
                        return;
                    }
                    if (turn.hasAction()) {
                        subject.applyLanguageIntent(
                                peerId, turn.action(), turn.visibleItemTargetId());
                    }
                    if (turn.reply().isBlank()
                            || turn.reply().equalsIgnoreCase("[SILENCE]")) {
                        return;
                    }
                    SpeechMessage utterance = SpeechMessage.create(
                            subjectId,
                            subject.getDisplayName().getString(),
                            peerId,
                            SpeechAct.STATEMENT,
                            turn.reply(),
                            level.getGameTime()
                    );
                    int delivered = PACSpeechNetwork.speak(
                            level, subject, subject.mind(), utterance);
                    if (delivered > 0) {
                        // Only a line that reached the peer may carry second-hand
                        // social evidence into that peer's private memory.
                        PACSpeechNetwork.shareGroundedSocialReport(subject, peerId, turn, level);
                    }
                })
        );
    }

    private static ServerPlayer currentlyVisiblePlayer(
            PACSubjectEntity subject,
            ServerLevel level
    ) {
        UUID playerId = subject.visiblePlayerId();
        if (playerId == null) return null;
        ServerPlayer player = level.getServer().getPlayerList().getPlayer(playerId);
        return player != null && PACSocialContact.isEligibleConversationPlayer(
                player.level() == level, player.isAlive(), player.isSpectator(), player.isCreative())
                ? player : null;
    }

    private static void tickPlayerInitiative(
            PACSubjectEntity subject,
            ServerLevel level,
            ServerPlayer player
    ) {
        if (player == null || !PACSocialContact.isEligibleConversationPlayer(
                player.level() == level, player.isAlive(), player.isSpectator(), player.isCreative())
                || !PACSpeechNetwork.hasMutualContact(subject, player)) {
            return;
        }
        UUID playerId = player.getUUID();

        long now = level.getGameTime();
        if (!cooldownElapsed(now, subject.lastPeerConversationAt(playerId))
                || !globalCooldownElapsed(level, now)) {
            return;
        }

        // The subject, not a shared template, decides whether it has something
        // worth saying. Pair and world cooldowns are reserved before inference.
        subject.markPeerConversationAt(playerId, now);
        LAST_GLOBAL_UTTERANCE.put(level, now);
        UUID subjectId = subject.getUUID();
        String playerName = player.getName().getString();
        PACLanguageRuntime.generateInitiativeTurn(subject, playerId, playerName)
                .whenComplete((turn, failure) -> level.getServer().execute(() -> {
                    if (failure != null) {
                        subject.markPeerConversationAt(playerId,
                                retryAfterFailedGeneration(level.getGameTime()));
                        LAST_GLOBAL_UTTERANCE.put(level, level.getGameTime());
                        LOGGER.warn("PAC player-initiative generation failed for subject {}: {}",
                                subjectId, rootMessage(failure), failure);
                        return;
                    }
                    if (turn == null || subject.isRemoved() || !subject.isAlive()
                            || subject.level() != level) {
                        return;
                    }
                    PACSpeechNetwork.applyIntentionReview(subject, playerId, turn, level);
                    PACSpeechNetwork.rememberUnmappedIntent(subject, playerId, turn, level);
                    if (player.isRemoved() || !player.isAlive() || player.isSpectator()
                            || player.level() != level
                            || !PACSpeechNetwork.hasMutualContact(subject, player)) {
                        return;
                    }
                    if (turn.hasAction()) {
                        subject.applyLanguageIntent(
                                playerId, turn.action(), turn.visibleItemTargetId());
                    }
                    String generated = turn.reply();
                    if (generated.isBlank() || generated.equalsIgnoreCase("[SILENCE]")) {
                        return;
                    }
                    SpeechMessage utterance = SpeechMessage.create(
                            subjectId,
                            subject.getDisplayName().getString(),
                            playerId,
                            SpeechAct.STATEMENT,
                            generated,
                            level.getGameTime()
                    );
                    PACSpeechNetwork.speak(level, subject, subject.mind(), utterance);
                }));
    }

    private static long retryAfterFailedGeneration(long now) {
        return Math.max(0L, now - PER_PEER_COOLDOWN_TICKS + GLOBAL_COOLDOWN_TICKS);
    }

    private static String rootMessage(Throwable throwable) {
        Throwable current = throwable;
        while (current.getCause() != null && current.getCause() != current) {
            current = current.getCause();
        }
        String message = current.getMessage();
        return current.getClass().getSimpleName()
                + (message == null || message.isBlank() ? "" : ": " + message);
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

    private static boolean hasMutualContact(LivingEntity first, LivingEntity second) {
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
