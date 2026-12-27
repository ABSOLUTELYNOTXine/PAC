package com.absolutelynotxine.pac.life;

import java.util.Objects;

/** Immutable lifecycle contract: terminal subjects cannot return to ALIVE. */
public record LifeCycle(LifeState state, DeathRecord deathRecord) {
    public LifeCycle {
        Objects.requireNonNull(state, "state");
        if (state == LifeState.ALIVE && deathRecord != null)
            throw new IllegalArgumentException("living subject cannot have a death record");
        if (state != LifeState.ALIVE && deathRecord == null)
            throw new IllegalArgumentException("terminal state requires a death record");
    }

    public static LifeCycle living() { return new LifeCycle(LifeState.ALIVE, null); }

    public LifeCycle die(DeathRecord record) {
        if (state != LifeState.ALIVE) throw new IllegalStateException("subject is already terminal");
        return new LifeCycle(LifeState.DECEASED, Objects.requireNonNull(record, "record"));
    }

    public LifeCycle enterLimbo() {
        if (state != LifeState.DECEASED) throw new IllegalStateException("only a deceased subject can enter Limbo");
        return new LifeCycle(LifeState.IN_LIMBO, deathRecord);
    }

    public boolean isTerminal() { return state != LifeState.ALIVE; }
}
