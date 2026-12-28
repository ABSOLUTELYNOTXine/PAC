package com.absolutelynotxine.pac.core;

import net.minecraft.nbt.CompoundTag;
import org.junit.jupiter.api.Test;

import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

final class PACMindDimensionMigrationTest {
    @Test
    void mindNbtRestorePassesDimensionIntoLegacyReasoningMigration() {
        UUID subjectId = UUID.randomUUID();
        PACMind original = new PACMind(subjectId);
        original.recordWorldRelation(
                "surface:123456789", "has_material", "minecraft:grass_block",
                true, 0.92D, "direct_visual_ray", 42L);
        CompoundTag saved = original.save();

        PACMind restored = PACMind.load(saved, "minecraft:the_nether");

        assertNotNull(restored);
        assertNotNull(restored.reasoningCore().belief(
                "surface:minecraft:the_nether|123456789",
                "has_material", "minecraft:grass_block"));
        assertNull(restored.reasoningCore().belief(
                "surface:123456789",
                "has_material", "minecraft:grass_block"));
    }

    @Test
    void mindNbtRestoreLeavesDimensionQualifiedFactsUntouched() {
        UUID subjectId = UUID.randomUUID();
        PACMind original = new PACMind(subjectId);
        original.recordWorldRelation(
                "surface:minecraft:overworld|123456789", "has_material", "minecraft:stone",
                true, 0.91D, "direct_visual_ray", 43L);
        CompoundTag saved = original.save();

        PACMind restored = PACMind.load(saved, "minecraft:the_nether");

        assertNotNull(restored);
        assertNotNull(restored.reasoningCore().belief(
                "surface:minecraft:overworld|123456789",
                "has_material", "minecraft:stone"));
        assertNull(restored.reasoningCore().belief(
                "surface:minecraft:the_nether|123456789",
                "has_material", "minecraft:stone"));
    }
}
