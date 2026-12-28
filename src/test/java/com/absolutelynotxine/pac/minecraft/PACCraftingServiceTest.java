package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACCraftingServiceTest {
    @Test
    void mapsShapedRecipeCellsIntoTheTwoByTwoGrid() {
        assertEquals(0, PACCraftingService.shapedGridIndex(0, 1));
        assertEquals(2, PACCraftingService.shapedGridIndex(1, 1));
        assertEquals(0, PACCraftingService.shapedGridIndex(0, 2));
        assertEquals(1, PACCraftingService.shapedGridIndex(1, 2));
        assertEquals(2, PACCraftingService.shapedGridIndex(2, 2));
        assertEquals(3, PACCraftingService.shapedGridIndex(3, 2));
    }

    @Test
    void autonomousCraftingPrioritizesOnlyRecognizedUsefulEquipmentTypes() {
        assertEquals(100, PACCraftingPlanner.priorityForItemClass(
                net.minecraft.world.item.ArmorItem.class));
        assertEquals(90, PACCraftingPlanner.priorityForItemClass(
                net.minecraft.world.item.ShieldItem.class));
        assertEquals(80, PACCraftingPlanner.priorityForItemClass(
                net.minecraft.world.item.PickaxeItem.class));
        assertEquals(75, PACCraftingPlanner.priorityForItemClass(
                net.minecraft.world.item.SwordItem.class));
        assertEquals(70, PACCraftingPlanner.priorityForItemClass(
                net.minecraft.world.item.AxeItem.class));
        assertEquals(60, PACCraftingPlanner.priorityForItemClass(
                net.minecraft.world.item.ShovelItem.class));
        assertEquals(45, PACCraftingPlanner.priorityForItemClass(
                net.minecraft.world.item.HoeItem.class));
        assertEquals(0, PACCraftingPlanner.priorityForItemClass(
                net.minecraft.world.item.Item.class));
    }

    @Test
    void shapedGridMappingRejectsInvalidWidthsAndIndices() {
        assertThrows(IllegalArgumentException.class,
                () -> PACCraftingService.shapedGridIndex(0, 0));
        assertThrows(IllegalArgumentException.class,
                () -> PACCraftingService.shapedGridIndex(0, 3));
        assertThrows(IllegalArgumentException.class,
                () -> PACCraftingService.shapedGridIndex(-1, 2));
    }
}
