package com.absolutelynotxine.pac.core;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.UUID;

/** Bounded autobiographical episode store for the first prototype. */
public final class PACMemory {
    public static final int DEFAULT_CAPACITY = 4096;
    private final int capacity;
    private final Deque<Experience> episodes = new ArrayDeque<>();

    public PACMemory() { this(DEFAULT_CAPACITY); }

    public PACMemory(int capacity) {
        if (capacity < 1) throw new IllegalArgumentException("capacity must be positive");
        this.capacity = capacity;
    }

    public synchronized void remember(Experience experience) {
        episodes.addLast(experience);
        while (episodes.size() > capacity) episodes.removeFirst();
    }

    public synchronized List<Experience> recent(int limit) {
        if (limit <= 0) return List.of();
        List<Experience> copy = new ArrayList<>(episodes);
        int from = Math.max(0, copy.size() - limit);
        return List.copyOf(copy.subList(from, copy.size()));
    }

    public synchronized List<Experience> snapshot() {
        return List.copyOf(episodes);
    }

    public synchronized long countRelated(UUID subjectId) {
        return episodes.stream().filter(e -> subjectId.equals(e.relatedSubject())).count();
    }

    public synchronized int size() { return episodes.size(); }
}
