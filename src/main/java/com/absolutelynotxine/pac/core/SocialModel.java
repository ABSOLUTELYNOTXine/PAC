package com.absolutelynotxine.pac.core;

import java.util.HashMap;
import java.util.Map;
import java.util.UUID;

/** Local social knowledge. Other subjects' private memories are never copied here. */
public final class SocialModel {
    private final Map<UUID, Relationship> relationships = new HashMap<>();
    private final Map<UUID, Double> hostility = new HashMap<>();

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

    /** Repeated aggression sharply lowers trust without erasing familiarity. */
    public synchronized void observeAggression(UUID other, double severity, long occurredAt) {
        if (other == null) return;
        Relationship old = relationships.getOrDefault(other, Relationship.unknown());
        if (old.deceased()) return;
        double strength = clamp(severity);
        hostility.put(other, clamp(hostility.getOrDefault(other, 0.0D)
                + 0.35D + 0.45D * strength));
        relationships.put(other, new Relationship(
                approach(old.familiarity(), 1.0D, 0.06D),
                clamp(old.bond() - 0.10D - 0.18D * strength),
                clamp(old.trust() - 0.16D - 0.28D * strength),
                old.sharedEpisodes() + 1L,
                occurredAt,
                false
        ));
    }

    /** Acknowledging an apology reduces hostility but does not erase the incident. */
    public synchronized void acceptApology(UUID other, long occurredAt) {
        if (other == null) return;
        Relationship old = relationships.getOrDefault(other, Relationship.unknown());
        if (old.deceased()) return;
        relationships.put(other, new Relationship(
                old.familiarity(), approach(old.bond(), Math.max(old.bond(), 0.35D), 0.16D),
                approach(old.trust(), Math.max(old.trust(), 0.45D), 0.22D),
                old.sharedEpisodes() + 1L, occurredAt, false
        ));
        hostility.put(other, clamp(hostility.getOrDefault(other, 0.0D) * 0.38D));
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

    public synchronized double hostilityToward(UUID other) {
        return hostility.getOrDefault(other, 0.0D);
    }

    /** A personally heard report influences attitude, but with lower weight than direct experience. */
    public synchronized void receiveReport(UUID other, double reportedHostility,
                                           double reliability, long occurredAt) {
        if (other == null) return;
        Relationship old = relationships.getOrDefault(other, Relationship.unknown());
        if (old.deceased()) return;
        double confidence = clamp(reliability) * 0.22D;
        double current = hostility.getOrDefault(other, 0.0D);
        double revised = current + (clamp(reportedHostility) - current) * confidence;
        hostility.put(other, clamp(revised));
        relationships.put(other, new Relationship(
                old.familiarity(),
                clamp(old.bond() - Math.max(0.0D, revised - current) * 0.10D),
                clamp(old.trust() - Math.max(0.0D, revised - current) * 0.14D),
                old.sharedEpisodes() + 1L,
                occurredAt,
                false
        ));
    }

    public synchronized Map<UUID, Double> hostilitySnapshot() {
        return Map.copyOf(hostility);
    }

    public synchronized void restoreHostility(UUID other, double value) {
        if (other != null && Double.isFinite(value)) hostility.put(other, clamp(value));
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
