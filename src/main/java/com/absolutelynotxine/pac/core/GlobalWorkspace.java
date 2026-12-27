package com.absolutelynotxine.pac.core;

import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Recurrent workspace with limited capacity. It holds competing content; it issues no goals. */
public final class GlobalWorkspace {
    public static final int DEFAULT_CAPACITY = 7;
    private static final double MIN_ACTIVATION = 0.015;
    private final int capacity;
    private final Map<String, WorkspaceEntry> active = new LinkedHashMap<>();

    public GlobalWorkspace() { this(DEFAULT_CAPACITY); }

    public GlobalWorkspace(int capacity) {
        if (capacity < 1) throw new IllegalArgumentException("capacity must be positive");
        this.capacity = capacity;
    }

    public synchronized void admit(String concept, Experience.Kind source, double salience, long now) {
        if (concept == null || concept.isBlank()) return;
        double incoming = clamp(salience);
        WorkspaceEntry previous = active.get(concept);
        double combined = previous == null ? incoming
                : 1.0 - ((1.0 - previous.activation()) * (1.0 - incoming));
        active.put(concept, new WorkspaceEntry(concept, source, clamp(combined), now));
        trim();
    }

    public synchronized void restore(WorkspaceEntry entry) {
        if (entry != null && entry.concept() != null && !entry.concept().isBlank()) {
            active.put(entry.concept(), entry);
            trim();
        }
    }

    public synchronized void advance(double elapsedSeconds) {
        if (elapsedSeconds <= 0.0) return;
        double retention = Math.exp(-Math.log(2.0) * elapsedSeconds / 12.0);
        active.replaceAll((key, value) -> new WorkspaceEntry(
                value.concept(), value.source(), value.activation() * retention, value.lastUpdated()));
        active.values().removeIf(entry -> entry.activation() < MIN_ACTIVATION);
    }

    public synchronized List<WorkspaceEntry> snapshot() {
        return active.values().stream()
                .sorted(Comparator.comparingDouble(WorkspaceEntry::activation).reversed())
                .limit(capacity)
                .toList();
    }

    private void trim() {
        while (active.size() > capacity) {
            String weakest = active.values().stream()
                    .min(Comparator.comparingDouble(WorkspaceEntry::activation))
                    .map(WorkspaceEntry::concept).orElse(null);
            if (weakest == null) return;
            active.remove(weakest);
        }
    }

    private static double clamp(double value) {
        return Math.max(0.0, Math.min(1.0, value));
    }
}
