package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.communication.SpeechAct;
import com.absolutelynotxine.pac.communication.SpeechMessage;
import com.absolutelynotxine.pac.core.Experience;
import com.absolutelynotxine.pac.core.PACMind;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.phys.AABB;

import java.util.Map;

/** Local voice transport. Each listener receives a private NBT inbox. */
public final class PACSpeechNetwork {
    public static final double RANGE = 50.0D;
    public static final int MAX_PENDING_MESSAGES = 32;
    private static final String SUBJECT_KEY = "pac_subject";
    private static final String TERMINAL_KEY = "pac_terminal_death";
    private static final String INBOX_KEY = "pac_speech_inbox";

    private PACSpeechNetwork() {
    }

    public static int speak(ServerLevel level, LivingEntity speaker, PACMind mind, SpeechMessage message) {
        if (level == null || speaker == null || mind == null || message == null
                || !isActiveSubject(speaker)
                || !speaker.getUUID().equals(mind.subjectId())
                || !speaker.getUUID().equals(message.speakerId())) {
            return 0;
        }
        mind.experience(new Experience(
                message.createdAt(),
                Experience.Kind.COMMUNICATION,
                "SPOKE " + message.act().name() + ": " + message.content(),
                null,
                Map.of("personal_relevance", 0.7, "novelty", 0.1)
        ));
        return speak(level, speaker, message);
    }

    public static int speak(ServerLevel level, LivingEntity speaker, SpeechMessage message) {
        if (level == null || speaker == null || message == null || level.isClientSide
                || !isActiveSubject(speaker) || !speaker.getUUID().equals(message.speakerId())) {
            return 0;
        }

        int subjectsReached = 0;
        AABB searchArea = speaker.getBoundingBox().inflate(RANGE);
        for (LivingEntity listener : level.getEntitiesOfClass(
                LivingEntity.class, searchArea, PACSpeechNetwork::isActiveSubject)) {
            if (listener == speaker) {
                continue;
            }
            if (listener.position().distanceToSqr(speaker.position()) > RANGE * RANGE) {
                continue;
            }
            enqueue(listener, message);
            subjectsReached++;
        }

        int playersReached = LocalSpeech.deliver(
                level,
                speaker.position(),
                message.speakerName(),
                net.minecraft.network.chat.Component.literal(message.content())
        );
        return subjectsReached + playersReached;
    }

    /** Routes player chat to nearby PAC subjects in the same dimension. */
    public static int receivePlayerChat(ServerPlayer player, String rawText) {
        if (player == null || player.isSpectator() || rawText == null || rawText.isBlank()
                || !(player.level() instanceof ServerLevel level)) {
            return 0;
        }
        boolean limbo = level.dimension().equals(PACDimensions.LIMBO);
        if (!limbo && !level.canSeeSky(player.blockPosition())) {
            return 0;
        }

        String content = rawText.strip();
        if (content.length() > SpeechMessage.MAX_CONTENT_LENGTH) {
            content = content.substring(0, SpeechMessage.MAX_CONTENT_LENGTH);
        }

        SpeechMessage message = SpeechMessage.create(
                player.getUUID(),
                player.getName().getString(),
                null,
                SpeechAct.STATEMENT,
                content,
                level.getGameTime()
        );

        int reached = 0;
        AABB searchArea = player.getBoundingBox().inflate(RANGE);
        for (LivingEntity listener : level.getEntitiesOfClass(
                LivingEntity.class, searchArea, PACSpeechNetwork::isActiveSubject)) {
            if (listener.position().distanceToSqr(player.position()) > RANGE * RANGE) {
                continue;
            }
            // Open-air speech requires the listener to be outside enclosed underground spaces too.
            if (!limbo && !level.canSeeSky(listener.blockPosition())) {
                continue;
            }
            enqueue(listener, message);
            reached++;
        }
        return reached;
    }

    public static int drainInbox(LivingEntity subject, PACMind mind) {
        if (subject == null || mind == null || !isActiveSubject(subject)
                || !subject.getUUID().equals(mind.subjectId())) {
            return 0;
        }

        CompoundTag data = subject.getPersistentData();
        ListTag inbox = data.getList(INBOX_KEY, Tag.TAG_COMPOUND);
        if (inbox.isEmpty()) {
            return 0;
        }

        data.remove(INBOX_KEY);
        int consumed = 0;
        for (int i = 0; i < inbox.size(); i++) {
            mind.hear(SpeechMessage.load(inbox.getCompound(i)));
            consumed++;
        }
        return consumed;
    }

    private static boolean isActiveSubject(LivingEntity entity) {
        CompoundTag data = entity.getPersistentData();
        boolean terminalLivingWorldDeath = data.getBoolean(TERMINAL_KEY);
        boolean inLimbo = entity.level().dimension().equals(PACDimensions.LIMBO);
        return entity.isAlive()
                && data.getBoolean(SUBJECT_KEY)
                && (!terminalLivingWorldDeath || inLimbo);
    }

    private static void enqueue(LivingEntity listener, SpeechMessage message) {
        CompoundTag data = listener.getPersistentData();
        ListTag inbox = data.getList(INBOX_KEY, Tag.TAG_COMPOUND);
        while (inbox.size() >= MAX_PENDING_MESSAGES) {
            inbox.remove(0);
        }
        inbox.add(message.save());
        data.put(INBOX_KEY, inbox);
    }
}
