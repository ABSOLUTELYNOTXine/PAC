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

/**
 * Local voice transport for PAC subjects. No message is broadcast to global chat.
 * Each listener has its own persistent inbox and private cognitive history.
 */
public final class PACSpeechNetwork {
    public static final double RANGE = 50.0D;
    public static final int MAX_PENDING_MESSAGES = 32;
    private static final String SUBJECT_KEY = "pac_subject";
    private static final String TERMINAL_KEY = "pac_terminal_death";
    private static final String INBOX_KEY = "pac_speech_inbox";

    private PACSpeechNetwork() { }

    /**
     * Records the speaker's own act of speaking, then delivers the utterance.
     * The actual wording must come from a future language faculty.
     */
    public static int speak(ServerLevel level, LivingEntity speaker, PACMind mind, SpeechMessage message) {
        if (level == null || speaker == null || mind == null || message == null
                || !isLivingSubject(speaker)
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

    /** Nearby PAC subjects perceive the utterance; open-air players see a local chat line. */
    public static int speak(ServerLevel level, LivingEntity speaker, SpeechMessage message) {
        if (level == null || speaker == null || message == null || level.isClientSide
                || !isLivingSubject(speaker) || !speaker.getUUID().equals(message.speakerId())) {
            return 0;
        }

        int subjectsReached = 0;
        AABB searchArea = speaker.getBoundingBox().inflate(RANGE);
        for (LivingEntity listener : level.getEntitiesOfClass(
                LivingEntity.class, searchArea, PACSpeechNetwork::isLivingSubject)) {
            if (listener == speaker) continue;
            if (listener.position().distanceToSqr(speaker.position()) > RANGE * RANGE) continue;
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

    /**
     * Routes the player's ordinary chat to nearby PAC subjects only when the
     * player is above ground. Vanilla chat distribution remains untouched.
     */
    public static int receivePlayerChat(ServerPlayer player, String rawText) {
        if (player == null || rawText == null || rawText.isBlank()
                || !(player.level() instanceof ServerLevel level)
                || !level.canSeeSky(player.blockPosition())) {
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
                LivingEntity.class, searchArea, PACSpeechNetwork::isLivingSubject)) {
            if (listener.position().distanceToSqr(player.position()) > RANGE * RANGE) continue;
            enqueue(listener, message);
            reached++;
        }
        return reached;
    }

    /** Moves pending speech into one subject's own autobiographical memory. */
    public static int drainInbox(LivingEntity subject, PACMind mind) {
        if (subject == null || mind == null || !isLivingSubject(subject)
                || !subject.getUUID().equals(mind.subjectId())) {
            return 0;
        }

        CompoundTag data = subject.getPersistentData();
        ListTag inbox = data.getList(INBOX_KEY, Tag.TAG_COMPOUND);
        if (inbox.isEmpty()) return 0;

        // Remove first to avoid duplicate delivery if a callback or save occurs during processing.
        data.remove(INBOX_KEY);
        int consumed = 0;
        for (int i = 0; i < inbox.size(); i++) {
            mind.hear(SpeechMessage.load(inbox.getCompound(i)));
            consumed++;
        }
        return consumed;
    }

    private static boolean isLivingSubject(LivingEntity entity) {
        CompoundTag data = entity.getPersistentData();
        return entity.isAlive()
                && data.getBoolean(SUBJECT_KEY)
                && !data.getBoolean(TERMINAL_KEY);
    }

    private static void enqueue(LivingEntity listener, SpeechMessage message) {
        CompoundTag data = listener.getPersistentData();
        ListTag inbox = data.getList(INBOX_KEY, Tag.TAG_COMPOUND);
        while (inbox.size() >= MAX_PENDING_MESSAGES) inbox.remove(0);
        inbox.add(message.save());
        data.put(INBOX_KEY, inbox);
    }
}
