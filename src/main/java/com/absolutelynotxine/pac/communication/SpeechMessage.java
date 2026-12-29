package com.absolutelynotxine.pac.communication;

import net.minecraft.nbt.CompoundTag;

import java.util.Objects;
import java.util.UUID;

/** One locally spoken utterance. Text is authored by a language faculty, not by this transport record. */
public record SpeechMessage(UUID messageId, UUID speakerId, String speakerName,
                            UUID recipientId, SpeechAct act, String content, long createdAt) {
    public static final int MAX_CONTENT_LENGTH = 512;

    public SpeechMessage {
        Objects.requireNonNull(messageId, "messageId");
        Objects.requireNonNull(speakerId, "speakerId");
        Objects.requireNonNull(speakerName, "speakerName");
        Objects.requireNonNull(act, "act");
        Objects.requireNonNull(content, "content");
        speakerName = speakerName.strip();
        content = content.strip();
        if (speakerName.isBlank()) throw new IllegalArgumentException("speakerName must not be blank");
        if (content.isBlank()) throw new IllegalArgumentException("content must not be blank");
        if (content.length() > MAX_CONTENT_LENGTH) {
            throw new IllegalArgumentException("speech content exceeds " + MAX_CONTENT_LENGTH + " characters");
        }
    }

    public static SpeechMessage create(UUID speakerId, String speakerName, UUID recipientId,
                                       SpeechAct act, String content, long createdAt) {
        return new SpeechMessage(UUID.randomUUID(), speakerId, speakerName, recipientId, act, content, createdAt);
    }

    public boolean isAddressedTo(UUID subjectId) {
        return recipientId == null || recipientId.equals(subjectId);
    }

    public CompoundTag save() {
        CompoundTag tag = new CompoundTag();
        tag.putUUID("messageId", messageId);
        tag.putUUID("speakerId", speakerId);
        tag.putString("speakerName", speakerName);
        if (recipientId != null) tag.putUUID("recipientId", recipientId);
        tag.putString("act", act.name());
        tag.putString("content", content);
        tag.putLong("createdAt", createdAt);
        return tag;
    }

    public static SpeechMessage load(CompoundTag tag) {
        SpeechAct parsedAct;
        try {
            parsedAct = SpeechAct.valueOf(tag.getString("act"));
        } catch (IllegalArgumentException exception) {
            parsedAct = SpeechAct.STATEMENT;
        }
        UUID messageId = tag.hasUUID("messageId") ? tag.getUUID("messageId") : UUID.randomUUID();
        UUID speakerId = tag.hasUUID("speakerId") ? tag.getUUID("speakerId") : new UUID(0L, 0L);
        UUID recipientId = tag.hasUUID("recipientId") ? tag.getUUID("recipientId") : null;
        String speakerName = tag.getString("speakerName");
        if (speakerName.isBlank()) speakerName = "Unknown";
        String content = tag.getString("content");
        if (content.isBlank()) content = "[unreadable speech]";
        if (content.length() > MAX_CONTENT_LENGTH) content = content.substring(0, MAX_CONTENT_LENGTH);
        return new SpeechMessage(messageId, speakerId, speakerName, recipientId,
                parsedAct, content, tag.getLong("createdAt"));
    }
}
