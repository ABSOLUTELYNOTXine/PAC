package com.absolutelynotxine.pac.minecraft;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;

import com.absolutelynotxine.pac.communication.SpeechMessage;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.UUID;

/**
 * Small private dialogue history for one subject.
 *
 * This is conversational context, not a shared tribe transcript. Each entity
 * stores its own recent user/peer turns and its own spoken replies in NBT.
 */
public final class PACConversationStateData {
    private static final int SCHEMA_VERSION = 2;
    private static final int MAX_TURNS = 8;
    private static final int MAX_SPEAKER_CHARS = 48;
    private static final int MAX_TEXT_CHARS = 320;

    private final Deque<Turn> turns = new ArrayDeque<>();

    public synchronized void record(String speaker, String text) {
        appendTurn(speaker, text, null);
    }

    /**
     * Records one transported utterance exactly once. Pending messages may be
     * retried after an inference failure, so their stable UUID is the de-duplication key.
     */
    public synchronized void recordMessage(SpeechMessage message) {
        if (message == null) return;
        for (Turn turn : turns) {
            if (message.messageId().equals(turn.messageId())) return;
        }
        appendTurn(message.speakerName(), message.content(), message.messageId());
    }

    private void appendTurn(String speaker, String text, UUID messageId) {
        String cleanSpeaker = clean(speaker, MAX_SPEAKER_CHARS);
        String cleanText = clean(text, MAX_TEXT_CHARS);
        if (cleanSpeaker.isBlank() || cleanText.isBlank()
                || cleanText.equalsIgnoreCase("[SILENCE]")) {
            return;
        }
        turns.addLast(new Turn(cleanSpeaker, cleanText, messageId));
        while (turns.size() > MAX_TURNS) turns.removeFirst();
    }

    public synchronized List<Turn> snapshot() {
        return List.copyOf(turns);
    }

    public synchronized String promptContext() {
        return promptContextExcluding(null);
    }

    /** Excludes the current incoming message because it is supplied separately in the prompt. */
    public synchronized String promptContextExcluding(UUID excludedMessageId) {
        StringBuilder result = new StringBuilder();
        for (Turn turn : turns) {
            if (excludedMessageId != null && excludedMessageId.equals(turn.messageId())) continue;
            result.append(turn.speaker()).append(": ")
                    .append(turn.text()).append('\n');
        }
        String context = result.toString().strip();
        return context.isEmpty() ? "No recent dialogue history is remembered." : context;
    }

    public synchronized void save(CompoundTag parent) {
        if (parent == null) return;
        CompoundTag saved = new CompoundTag();
        saved.putInt("schema", SCHEMA_VERSION);
        ListTag entries = new ListTag();
        for (Turn turn : turns) {
            CompoundTag entry = new CompoundTag();
            entry.putString("speaker", turn.speaker());
            entry.putString("text", turn.text());
            if (turn.messageId() != null) entry.putUUID("messageId", turn.messageId());
            entries.add(entry);
        }
        saved.put("turns", entries);
        parent.put("pac_conversation_state", saved);
    }

    public synchronized void load(CompoundTag parent) {
        turns.clear();
        if (parent == null || !parent.contains("pac_conversation_state", Tag.TAG_COMPOUND)) return;
        CompoundTag saved = parent.getCompound("pac_conversation_state");
        int schema = saved.getInt("schema");
        if (schema < 1 || schema > SCHEMA_VERSION
                || !saved.contains("turns", Tag.TAG_LIST)) {
            return;
        }
        ListTag entries = saved.getList("turns", Tag.TAG_COMPOUND);
        int start = Math.max(0, entries.size() - MAX_TURNS);
        for (int index = start; index < entries.size(); index++) {
            CompoundTag entry = entries.getCompound(index);
            String speaker = clean(entry.getString("speaker"), MAX_SPEAKER_CHARS);
            String text = clean(entry.getString("text"), MAX_TEXT_CHARS);
            if (!speaker.isBlank() && !text.isBlank()) {
                UUID messageId = entry.hasUUID("messageId") ? entry.getUUID("messageId") : null;
                turns.addLast(new Turn(speaker, text, messageId));
            }
        }
    }

    public synchronized void clear() {
        turns.clear();
    }

    private static String clean(String value, int limit) {
        if (value == null) return "";
        String result = value.replaceAll("[\\r\\n]+", " ").replaceAll("\\s{2,}", " ").strip();
        if (result.length() > limit) result = result.substring(0, limit).stripTrailing();
        return result;
    }

    public record Turn(String speaker, String text, UUID messageId) {
        public Turn(String speaker, String text) {
            this(speaker, text, null);
        }
    }
}
