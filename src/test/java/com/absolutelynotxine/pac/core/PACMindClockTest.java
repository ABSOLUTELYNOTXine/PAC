package com.absolutelynotxine.pac.core;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;
import org.junit.jupiter.api.Test;

import java.util.Map;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

class PACMindClockTest {
    @Test
    void advancesInMinecraftGameTicksRatherThanMilliseconds() {
        PACMind mind = new PACMind(UUID.randomUUID());
        mind.advance(0.05D);
        assertEquals(1L, mind.cognitiveClockTicks());
        mind.advance(0.10D);
        assertEquals(3L, mind.cognitiveClockTicks());
    }

    @Test
    void authoritativeWorldTickKeepsSyntheticWorkspaceEventsAligned() {
        PACMind mind = new PACMind(UUID.randomUUID());
        mind.advance(0.05D, 12_000L);
        assertEquals(12_000L, mind.cognitiveClockTicks());
        WorkspaceEntry socialTension = mind.snapshot().attendedContents().stream()
                .filter(entry -> entry.concept().equals("social_connection_tension"))
                .findFirst().orElseThrow();
        assertEquals(12_000L, socialTension.lastUpdated());
    }

    @Test
    void newClockSurvivesSaveAndLoad() {
        PACMind mind = new PACMind(UUID.randomUUID());
        mind.advance(0.05D, 2_500L);
        mind.experience(new Experience(2_500L, Experience.Kind.PERCEPTION,
                "test_observation", null, Map.of("novelty", 0.5D)));
        PACMind restored = PACMind.load(mind.save());
        assertEquals(2_500L, restored.cognitiveClockTicks());
    }

    @Test
    void migratesLegacyMillisecondClockAndNeverMovesBehindStoredEvents() {
        PACMind mind = new PACMind(UUID.randomUUID());
        mind.experience(new Experience(9_000L, Experience.Kind.PERCEPTION,
                "later_event", null, Map.of()));
        CompoundTag legacy = mind.save();
        legacy.remove("cognitiveClockTicks");
        legacy.remove("mindSchemaVersion");
        legacy.putLong("cognitiveClockMillis", 400_000L);
        PACMind restored = PACMind.load(legacy);
        assertEquals(9_000L, restored.cognitiveClockTicks());
    }

    @Test
    void migrationUsesWorkspaceTimestampWhenItIsNewerThanOldClock() {
        CompoundTag legacy = new PACMind(UUID.randomUUID()).save();
        legacy.remove("cognitiveClockTicks");
        legacy.remove("mindSchemaVersion");
        legacy.putLong("cognitiveClockMillis", 5_000L);
        ListTag workspace = legacy.getList("workspace", Tag.TAG_COMPOUND);
        CompoundTag event = new CompoundTag();
        event.putString("concept", "old_attention");
        event.putString("source", Experience.Kind.PERCEPTION.name());
        event.putDouble("activation", 0.6D);
        event.putLong("lastUpdated", 250L);
        workspace.add(event);
        legacy.put("workspace", workspace);
        PACMind restored = PACMind.load(legacy);
        assertEquals(250L, restored.cognitiveClockTicks());
    }
}
