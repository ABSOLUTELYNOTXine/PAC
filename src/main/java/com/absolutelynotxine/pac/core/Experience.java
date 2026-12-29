package com.absolutelynotxine.pac.core;

import java.util.Map;
import java.util.Objects;
import java.util.UUID;

/** A typed event in one subject's own timeline, not a sentence or command. */
public record Experience(long occurredAt, Kind kind, String concept,
                         UUID relatedSubject, Map<String, Double> evidence) {
    public Experience {
        Objects.requireNonNull(kind, "kind");
        Objects.requireNonNull(concept, "concept");
        if (concept.isBlank()) throw new IllegalArgumentException("concept must not be blank");
        evidence = evidence == null ? Map.of() : Map.copyOf(evidence);
    }

    public double evidence(String key, double fallback) {
        return evidence.getOrDefault(key, fallback);
    }

    public enum Kind {
        PERCEPTION, ACTION_OUTCOME, DISCOVERY, THREAT, SOCIAL_INTERACTION,
        SOCIAL_LOSS, SOCIAL_OBSERVATION, MEMORY_CUE, REFLECTION, COMMUNICATION
    }
}
