package com.absolutelynotxine.pac.life;

import org.junit.jupiter.api.Test;
import java.util.UUID;
import static org.junit.jupiter.api.Assertions.*;

class LifeCycleTest {
    @Test
    void deathCanOnlyMoveForwardIntoLimbo() {
        UUID id = UUID.randomUUID();
        DeathRecord record = new DeathRecord(id, 100L, "unknown_cause", "overworld:12,64,-8");
        LifeCycle deceased = LifeCycle.living().die(record);
        LifeCycle limbo = deceased.enterLimbo();
        assertEquals(LifeState.DECEASED, deceased.state());
        assertEquals(LifeState.IN_LIMBO, limbo.state());
        assertTrue(limbo.isTerminal());
        assertThrows(IllegalStateException.class, limbo::enterLimbo);
        assertThrows(IllegalStateException.class, () -> limbo.die(record));
    }
}
