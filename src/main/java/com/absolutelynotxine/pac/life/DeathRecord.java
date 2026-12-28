package com.absolutelynotxine.pac.life;

import java.util.Objects;
import java.util.UUID;

public record DeathRecord(UUID subjectId, long occurredAt, String causeCode, String finalLocation) {
    public DeathRecord {
        Objects.requireNonNull(subjectId, "subjectId");
        Objects.requireNonNull(causeCode, "causeCode");
        Objects.requireNonNull(finalLocation, "finalLocation");
    }
}
