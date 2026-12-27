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

import java.text.Normalizer;
import java.util.Locale;
import java.util.Map;

/** Local voice transport and single-speaker conversation arbitration. */
public final class PACSpeechNetwork {
    public static final double RANGE = 50.0D;
    public static final int MAX_PENDING_MESSAGES = 32;
    private static final long RESPONSE_COOLDOWN_TICKS = 50L;
    private static final String SUBJECT_KEY = "pac_subject";
    private static final String TERMINAL_KEY = "pac_terminal_death";
    private static final String INBOX_KEY = "pac_speech_inbox";
    private static final String LAST_REPLY_TICK_KEY = "pac_last_reply_tick";

    private PACSpeechNetwork() {
    }

    public static int speak(ServerLevel level, LivingEntity speaker, PACMind mind, SpeechMessage message) {
        if (level == null || speaker == null || mind == null || message == null
                || !isActiveSubject(speaker)
                || !speaker.getUUID().equals(mind.subjectId())
                || !speaker.getUUID().equals(message.speakerId())) {
            return 0;
        }
        double warmth = switch (message.act()) {
            case GREETING, OFFER -> 0.65D;
            case FAREWELL -> 0.55D;
            case WARNING, DISAGREEMENT -> 0.35D;
            default -> 0.50D;
        };
        mind.experience(new Experience(
                message.createdAt(),
                Experience.Kind.COMMUNICATION,
                "SPOKE " + message.act().name() + ": " + message.content(),
                message.recipientId(),
                Map.of(
                        "personal_relevance", 0.7D,
                        "novelty", 0.1D,
                        "warmth", warmth,
                        "reliability", 0.5D
                )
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
            if (listener == speaker
                    || listener.position().distanceToSqr(speaker.position()) > RANGE * RANGE) {
                continue;
            }
            double distanceSquared = listener.position().distanceToSqr(speaker.position());
            int occluders = LocalSpeech.countOccludingBlocks(
                    level, speaker.getEyePosition(), listener.getEyePosition()
            );
            if (!LocalSpeech.canHear(distanceSquared, occluders, false)) continue;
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
        String content = rawText.strip();
        if (content.length() > SpeechMessage.MAX_CONTENT_LENGTH) {
            content = content.substring(0, SpeechMessage.MAX_CONTENT_LENGTH);
        }

        SpeechMessage message = SpeechMessage.create(
                player.getUUID(),
                player.getName().getString(),
                null,
                classifyPlayerUtterance(content),
                content,
                level.getGameTime()
        );

        int reached = 0;
        AABB searchArea = player.getBoundingBox().inflate(RANGE);
        for (LivingEntity listener : level.getEntitiesOfClass(
                LivingEntity.class, searchArea, PACSpeechNetwork::isActiveSubject)) {
            double distanceSquared = listener.position().distanceToSqr(player.position());
            if (distanceSquared > RANGE * RANGE) continue;
            int occluders = LocalSpeech.countOccludingBlocks(
                    level, player.getEyePosition(), listener.getEyePosition()
            );
            if (!LocalSpeech.canHear(distanceSquared, occluders, false)) continue;
            enqueue(listener, message);
            reached++;
        }
        return reached;
    }

    /** Consumes private messages and lets only the nearest subject answer a player utterance. */
    public static int drainInbox(PACSubjectEntity subject, PACMind mind) {
        if (subject == null || mind == null || !isActiveSubject(subject)
                || !subject.getUUID().equals(mind.subjectId())) {
            return 0;
        }

        CompoundTag data = subject.getPersistentData();
        ListTag inbox = data.getList(INBOX_KEY, Tag.TAG_COMPOUND);
        if (inbox.isEmpty()) return 0;

        data.remove(INBOX_KEY);
        int consumed = 0;
        for (int index = 0; index < inbox.size(); index++) {
            SpeechMessage heard = SpeechMessage.load(inbox.getCompound(index));
            if (!heard.isAddressedTo(subject.getUUID())) continue;
            mind.hear(heard);
            consumed++;

            if (!(subject.level() instanceof ServerLevel level)
                    || heard.speakerId().equals(subject.getUUID())
                    || !canRespondTo(subject, heard, level)) {
                continue;
            }
            if (heard.recipientId() != null
                    && heard.act() != SpeechAct.GREETING
                    && heard.act() != SpeechAct.QUESTION) {
                continue;
            }

            long now = level.getGameTime();
            long lastReply = data.getLong(LAST_REPLY_TICK_KEY);
            if (data.contains(LAST_REPLY_TICK_KEY) && now - lastReply < RESPONSE_COOLDOWN_TICKS) continue;

            PACDialogueEngine.Reply reply = PACDialogueEngine.respond(subject, heard);
            if (reply == null || reply.content().isBlank()) continue;

            data.putLong(LAST_REPLY_TICK_KEY, now);
            boolean peerUtterance = heard.recipientId() != null;
            SpeechMessage response = SpeechMessage.create(
                    subject.getUUID(),
                    subject.getDisplayName().getString(),
                    peerUtterance ? heard.speakerId() : null,
                    reply.act(),
                    reply.content(),
                    now
            );
            speak(level, subject, mind, response);
        }
        return consumed;
    }

    /**
     * Small intent triage for incoming player speech. It changes urgency and
     * the response faculty, but is not a general language-understanding model.
     */
    static SpeechAct classifyPlayerUtterance(String content) {
        if (content == null || content.isBlank()) return SpeechAct.STATEMENT;
        String normalized = Normalizer.normalize(content, Normalizer.Form.NFKC)
                .toLowerCase(Locale.ROOT).strip();

        if (containsAny(normalized,
                "сейчас я тебя убью", "я тебя убью", "я убью тебя",
                "сейчас убью тебя", "нападу на тебя", "сейчас я на тебя нападу",
                "я на тебя нападу", "напасть на тебя", "я собираюсь напасть",
                "kill you", "i will kill you", "attack you",
                "i will attack", "i am going to attack", "i'm going to attack")) {
            return SpeechAct.WARNING;
        }
        if (containsAny(normalized, "держи", "на держи", "вот держи",
                "take this", "here you go")) {
            return SpeechAct.OFFER;
        }
        if (containsAny(normalized, "привет", "здравств", "доброе утро",
                "добрый день", "добрый вечер", "hello", "hey", "hi")) {
            return SpeechAct.GREETING;
        }
        if (normalized.endsWith("?")) return SpeechAct.QUESTION;
        return SpeechAct.STATEMENT;
    }

    private static boolean containsAny(String value, String... candidates) {
        for (String candidate : candidates) {
            boolean shortAsciiWord = candidate.length() <= 3
                    && candidate.chars().allMatch(ch -> ch < 128);
            if (shortAsciiWord ? containsWord(value, candidate) : value.contains(candidate)) {
                return true;
            }
        }
        return false;
    }

    private static boolean containsWord(String value, String word) {
        int start = value.indexOf(word);
        while (start >= 0) {
            int end = start + word.length();
            boolean leftBoundary = start == 0 || !isWordCharacter(value.charAt(start - 1));
            boolean rightBoundary = end == value.length() || !isWordCharacter(value.charAt(end));
            if (leftBoundary && rightBoundary) return true;
            start = value.indexOf(word, start + 1);
        }
        return false;
    }

    private static boolean isWordCharacter(char value) {
        return Character.isLetterOrDigit(value) || value == '_';
    }

    private static boolean canRespondTo(PACSubjectEntity subject,
                                        SpeechMessage heard,
                                        ServerLevel level) {
        if (heard.recipientId() == null) {
            return isNearestRespondent(subject, heard, level);
        }
        if (!heard.recipientId().equals(subject.getUUID())
                || heard.speakerId().compareTo(subject.getUUID()) >= 0) {
            return false;
        }

        AABB searchArea = subject.getBoundingBox().inflate(RANGE);
        for (PACSubjectEntity speaker : level.getEntitiesOfClass(
                PACSubjectEntity.class,
                searchArea,
                candidate -> candidate.getUUID().equals(heard.speakerId())
                        && isActiveSubject(candidate))) {
            double distance = subject.distanceToSqr(speaker);
            if (distance > RANGE * RANGE) return false;
            int occluders = LocalSpeech.countOccludingBlocks(
                    level, speaker.getEyePosition(), subject.getEyePosition()
            );
            return LocalSpeech.canHear(distance, occluders, false);
        }
        return false;
    }

    private static boolean isNearestRespondent(PACSubjectEntity subject,
                                               SpeechMessage heard,
                                               ServerLevel level) {
        ServerPlayer speaker = level.getServer().getPlayerList().getPlayer(heard.speakerId());
        if (speaker == null || speaker.isSpectator()) return false;

        AABB area = speaker.getBoundingBox().inflate(RANGE);
        PACSubjectEntity nearest = null;
        double nearestDistance = Double.MAX_VALUE;
        for (PACSubjectEntity candidate : level.getEntitiesOfClass(
                PACSubjectEntity.class, area, PACSpeechNetwork::isActiveSubject)) {
            double distance = candidate.distanceToSqr(speaker);
            if (distance > RANGE * RANGE) continue;
            int occluders = LocalSpeech.countOccludingBlocks(
                    level, speaker.getEyePosition(), candidate.getEyePosition()
            );
            if (!LocalSpeech.canHear(distance, occluders, false)) continue;
            if (distance < nearestDistance) {
                nearest = candidate;
                nearestDistance = distance;
            }
        }
        return nearest == subject;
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
        while (inbox.size() >= MAX_PENDING_MESSAGES) inbox.remove(0);
        inbox.add(message.save());
        data.put(INBOX_KEY, inbox);
    }
}
