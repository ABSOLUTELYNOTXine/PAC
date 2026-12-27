package com.absolutelynotxine.pac.core;

import java.util.HashMap;
import java.util.Map;
import java.util.UUID;

/** Local social knowledge. Other subjects' private memories are never copied here. */
public final class SocialModel {
    private final Map<UUID, Relationship> relationships = new HashMap<>();

    public synchronized void observeInteraction(UUID other, double warmth, double reliability, long occurredAt) {
        Relationship old = relationships.getOrDefault(other, Relationship.unknown());
        if (old.deceased()) return;
        double w = clamp(warmth);
        double r = clamp(reliability);
        relationships.put(other, new Relationship(
                approach(old.familiarity(), 1.0, 0.08),
                approach(old.bond(), (w * 0.75) + (r * 0.25), 0.035),
                approach(old.trust(), r, 0.045),
                old.sharedEpisodes() + 1,
                occurredAt,
                false
        ));
    }

    public synchronized void observePresence(UUID other, double familiarity, long occurredAt) {
        Relationship old = relationships.getOrDefault(other, Relationship.unknown());
        if (old.deceased()) return;
        relationships.put(other, new Relationship(
                approach(old.familiarity(), Math.max(old.familiarity(), clamp(familiarity)), 0.03),
                old.bond(), old.trust(), old.sharedEpisodes(), occurredAt, false
        ));
    }

    public synchronized Relationship relationshipWith(UUID other) {
        return relationships.getOrDefault(other, Relationship.unknown());
    }

    public synchronized double markDeceased(UUID other) {
        Relationship old = relationships.getOrDefault(other, Relationship.unknown());
        if (!old.deceased()) {
            relationships.put(other, new Relationship(
                    old.familiarity(), old.bond(), old.trust(), old.sharedEpisodes(),
                    old.lastContactAt(), true
            ));
        }
        return old.deceased() ? 0.0 : old.bond();
    }

    public synchronized Map<UUID, Relationship> snapshot() {
        return Map.copyOf(relationships);
    }

    public synchronized void restore(UUID other, Relationship relationship) {
        relationships.put(other, relationship);
    }

    public synchronized int knownRelationshipCount() { return relationships.size(); }

    public synchronized int livingKnownRelationshipCount() {
        return (int) relationships.values().stream().filter(r -> !r.deceased()).count();
    }

    private static double approach(double current, double target, double rate) {
        return clamp(current + (target - current) * rate);
    }

    private static double clamp(double value) {
        return Math.max(0.0, Math.min(1.0, value));
    }
}
