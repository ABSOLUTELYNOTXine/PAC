package com.absolutelynotxine.pac.minecraft;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;

import com.absolutelynotxine.pac.communication.SpeechMessage;

import java.util.ArrayDeque;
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
    private static final int SCHEMA_VERSION = 3;
    private static final int MAX_TURNS = 8;
    static final int LANGUAGE_CONTEXT_MAX_CHARS = 520;
    private static final int MAX_TRACKED_MESSAGE_IDS = 64;
    private static final int MAX_SPEAKER_CHARS = 48;
    private static final int MAX_TEXT_CHARS = 320;

    private final Deque<Turn> turns = new ArrayDeque<>();
    private final Deque<UUID> recordedMessageIds = new ArrayDeque<>();

    public synchronized void record(String speaker, String text) {
        appendTurn(speaker, text, null);
    }

    /**
     * Records one transported utterance exactly once. Pending messages may be
     * retried after an inference failure, so their stable UUID is the de-duplication key.
     */
    public synchronized void recordMessage(SpeechMessage message) {
        if (message == null || recordedMessageIds.contains(message.messageId())) return;
        if (appendTurn(message.speakerName(), message.content(), message.messageId())) {
            rememberMessageId(message.messageId());
        }
    }

    private boolean appendTurn(String speaker, String text, UUID messageId) {
        String cleanSpeaker = clean(speaker, MAX_SPEAKER_CHARS);
        String cleanText = clean(text, MAX_TEXT_CHARS);
        if (cleanSpeaker.isBlank() || cleanText.isBlank()
                || cleanText.equalsIgnoreCase("[SILENCE]")) {
            return false;
        }
        turns.addLast(new Turn(cleanSpeaker, cleanText, messageId));
        while (turns.size() > MAX_TURNS) turns.removeFirst();
        return true;
    }

    public synchronized boolean hasRecordedMessageId(UUID messageId) {
        return messageId != null && recordedMessageIds.contains(messageId);
    }

    private void rememberMessageId(UUID messageId) {
        if (messageId == null || recordedMessageIds.contains(messageId)) return;
        recordedMessageIds.addLast(messageId);
        while (recordedMessageIds.size() > MAX_TRACKED_MESSAGE_IDS) {
            recordedMessageIds.removeFirst();
        }
    }

    public synchronized List<Turn> snapshot() {
        return List.copyOf(turns);
    }

    public synchronized String promptContext() {
        return promptContextExcluding(null);
    }

    public synchronized String promptContext(int maxCharacters) {
        return promptContextExcluding(null, maxCharacters);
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

    /**
     * Keeps the newest complete turns that fit the language-model context budget,
     * while rendering those turns in their original chronological order.
     */
    public synchronized String promptContextExcluding(UUID excludedMessageId, int maxCharacters) {
        if (maxCharacters <= 0) {
            return "No recent dialogue history is remembered.";
        }
        java.util.ArrayList<Turn> newestFirst = new java.util.ArrayList<>();
        int usedCharacters = 0;
        var iterator = turns.descendingIterator();
        while (iterator.hasNext()) {
            Turn turn = iterator.next();
            if (excludedMessageId != null && excludedMessageId.equals(turn.messageId())) continue;
            int entryLength = turn.speaker().length() + 2 + turn.text().length();
            int separatorLength = newestFirst.isEmpty() ? 0 : 1;
            if (usedCharacters + separatorLength + entryLength > maxCharacters) break;
            newestFirst.add(turn);
            usedCharacters += separatorLength + entryLength;
        }
        if (newestFirst.isEmpty()) {
            return "No recent dialogue history is remembered.";
        }
        StringBuilder result = new StringBuilder(usedCharacters);
        for (int index = newestFirst.size() - 1; index >= 0; index--) {
            if (result.length() > 0) result.append('\n');
            Turn turn = newestFirst.get(index);
            result.append(turn.speaker()).append(": ").append(turn.text());
        }
        return result.toString();
    }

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
        ListTag messageIds = new ListTag();
        for (UUID messageId : recordedMessageIds) {
            CompoundTag entry = new CompoundTag();
            entry.putUUID("id", messageId);
            messageIds.add(entry);
        }
        saved.put("message_ids", messageIds);
        parent.put("pac_conversation_state", saved);
    }

    public synchronized void load(CompoundTag parent) {
        turns.clear();
        recordedMessageIds.clear();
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
                rememberMessageId(messageId);
            }
        }
        if (saved.contains("message_ids", Tag.TAG_LIST)) {
            ListTag messageIds = saved.getList("message_ids", Tag.TAG_COMPOUND);
            for (int index = 0; index < messageIds.size(); index++) {
                CompoundTag entry = messageIds.getCompound(index);
                if (entry.hasUUID("id")) rememberMessageId(entry.getUUID("id"));
            }
        }
    }

    public synchronized void clear() {
        turns.clear();
        recordedMessageIds.clear();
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
