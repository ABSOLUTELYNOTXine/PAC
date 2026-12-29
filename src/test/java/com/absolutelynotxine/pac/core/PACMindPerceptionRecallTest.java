package com.absolutelynotxine.pac.core;

import org.junit.jupiter.api.Test;

import java.util.Map;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

class PACMindPerceptionRecallTest {
    @Test
    void recallsOnlyRecentPersonallyObservedSurfaceContexts() {
        PACMind mind = new PACMind(UUID.randomUUID());
        mind.experience(new Experience(
                100L, Experience.Kind.PERCEPTION, "visible_surface:sand@4,64,2",
                null, Map.of("novelty", 0.8D)
        ));
        mind.experience(new Experience(
                110L, Experience.Kind.PERCEPTION, "visible_surface:stone@5,64,2",
                null, Map.of("novelty", 0.7D)
        ));
        mind.experience(new Experience(
                120L, Experience.Kind.PERCEPTION, "unrelated visual cue",
                null, Map.of("novelty", 0.9D)
        ));
        mind.experience(new Experience(
                130L, Experience.Kind.COMMUNICATION, "player said hello",
                UUID.randomUUID(), Map.of()
        ));

        assertEquals(
                java.util.List.of("stone", "sand"),
                mind.recentlyObservedSurfaceContexts(150L, 100L, 3)
        );
    }

    @Test
    void ignoresOldFutureAndNonPerceptionEpisodes() {
        PACMind mind = new PACMind(UUID.randomUUID());
        mind.experience(new Experience(
                10L, Experience.Kind.PERCEPTION, "visible_surface:gravel@1,2,3",
                null, Map.of()
        ));
        mind.experience(new Experience(
                200L, Experience.Kind.PERCEPTION, "visible_surface:sand@1,2,3",
                null, Map.of()
        ));

        assertTrue(mind.recentlyObservedSurfaceContexts(100L, 50L, 5).isEmpty());
    }

    @Test
    void observationRecallIsBoundedAndDeduplicated() {
        PACMind mind = new PACMind(UUID.randomUUID());
        mind.experience(new Experience(
                1L, Experience.Kind.PERCEPTION, "visible_surface:sand@1,1,1",
                null, Map.of()
        ));
        mind.experience(new Experience(
                2L, Experience.Kind.PERCEPTION, "visible_surface:sand@2,2,2",
                null, Map.of()
        ));
        mind.experience(new Experience(
                3L, Experience.Kind.PERCEPTION, "visible_surface:stone@3,3,3",
                null, Map.of()
        ));

        assertEquals(
                java.util.List.of("stone", "sand"),
                mind.recentlyObservedSurfaceContexts(3L, 10L, 2)
        );
    }
}
