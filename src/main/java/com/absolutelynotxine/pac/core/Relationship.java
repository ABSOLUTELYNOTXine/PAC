package com.absolutelynotxine.pac.core;

/** A relationship model learned from this subject's own interactions. */
public record Relationship(double familiarity, double bond, double trust,
                           long sharedEpisodes, long lastContactAt, boolean deceased) {
    public static Relationship unknown() {
        return new Relationship(0.0, 0.0, 0.0, 0L, 0L, false);
    }
}
