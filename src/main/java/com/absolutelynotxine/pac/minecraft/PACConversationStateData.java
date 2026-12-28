package com.absolutelynotxine.pac.minecraft;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;

/**
 * Small private dialogue history for one subject.
 *
 * This is conversational context, not a shared tribe transcript. Each entity
 * stores its own recent user/peer turns and its own spoken replies in NBT.
 */
public final class PACConversationStateData {
    private static final int SCHEMA_VERSION = 1;
    private static final int MAX_TURNS = 8;
    private static final int MAX_SPEAKER_CHARS = 48;
    private static final int MAX_TEXT_CHARS = 320;

    private final Deque<Turn> turns = new ArrayDeque<>();

    public synchronized void record(String speaker, String text) {
        String cleanSpeaker = clean(speaker, MAX_SPEAKER_CHARS);
        String cleanText = clean(text, MAX_TEXT_CHARS);
        if (cleanSpeaker.isBlank() || cleanText.isBlank()
                || cleanText.equalsIgnoreCase("[SILENCE]")) {
            return;
        }
        turns.addLast(new Turn(cleanSpeaker, cleanText));
        while (turns.size() > MAX_TURNS) turns.removeFirst();
    }

    public synchronized List<Turn> snapshot() {
        return List.copyOf(turns);
    }

    public synchronized String promptContext() {
        if (turns.isEmpty()) return "No recent dialogue history is remembered.";
        StringBuilder result = new StringBuilder();
        for (Turn turn : turns) {
            result.append(turn.speaker()).append(": ")
                    .append(turn.text()).append('\n');
        }
        return result.toString().strip();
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
            entries.add(entry);
        }
        saved.put("turns", entries);
        parent.put("pac_conversation_state", saved);
    }

    public synchronized void load(CompoundTag parent) {
        turns.clear();
        if (parent == null || !parent.contains("pac_conversation_state", Tag.TAG_COMPOUND)) return;
        CompoundTag saved = parent.getCompound("pac_conversation_state");
        if (saved.getInt("schema") != SCHEMA_VERSION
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
                turns.addLast(new Turn(speaker, text));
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

    public record Turn(String speaker, String text) {
    }
}
