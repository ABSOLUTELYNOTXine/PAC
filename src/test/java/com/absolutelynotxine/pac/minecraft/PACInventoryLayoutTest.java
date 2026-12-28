package com.absolutelynotxine.pac.minecraft;

import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.item.Items;
import net.minecraft.world.item.ItemStack;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACInventoryLayoutTest {
    @Test
    void exposesTheVanillaMainInventoryShape() {
        assertEquals(9, PACInventory.HOTBAR_SIZE);
        assertEquals(27, PACInventory.MAIN_INVENTORY_SIZE);
        assertEquals(36, PACInventory.MAIN_SLOT_COUNT);
        assertEquals(36, PACInventory.SLOT_COUNT);
        assertTrue(PACInventory.isHotbarSlot(0));
        assertTrue(PACInventory.isHotbarSlot(8));
        assertFalse(PACInventory.isHotbarSlot(9));
        assertTrue(PACInventory.isMainInventorySlot(9));
        assertTrue(PACInventory.isMainInventorySlot(35));
        assertFalse(PACInventory.isMainInventorySlot(36));
    }

    @Test
    void mapsArmourSlotsFromFeetUpAndIncludesAnOffhand() {
        assertEquals(EquipmentSlot.FEET, PACInventory.equipmentSlotForContainerIndex(36));
        assertEquals(EquipmentSlot.LEGS, PACInventory.equipmentSlotForContainerIndex(37));
        assertEquals(EquipmentSlot.CHEST, PACInventory.equipmentSlotForContainerIndex(38));
        assertEquals(EquipmentSlot.HEAD, PACInventory.equipmentSlotForContainerIndex(39));
        assertEquals(EquipmentSlot.OFFHAND, PACInventory.equipmentSlotForContainerIndex(40));
        assertNull(PACInventory.equipmentSlotForContainerIndex(41));
        assertEquals(41, PACInventory.STORAGE_SLOT_COUNT);
        assertEquals(45, PACInventory.MENU_SLOT_COUNT);
    }

    @Test
    void automaticOffhandCandidateIsLimitedToARealShieldItem() {
        assertTrue(PACInventory.isAutomaticShieldCandidate(new ItemStack(Items.SHIELD)));
        assertFalse(PACInventory.isAutomaticShieldCandidate(new ItemStack(Items.STICK)));
        assertFalse(PACInventory.isAutomaticShieldCandidate(ItemStack.EMPTY));
        assertFalse(PACInventory.isAutomaticShieldCandidate(null));
    }

    @Test
    void hotbarSelectionIsAlwaysBoundedToNineSlots() {
        assertEquals(0, PACInventory.clampHotbarSlot(-1));
        assertEquals(0, PACInventory.clampHotbarSlot(0));
        assertEquals(8, PACInventory.clampHotbarSlot(8));
        assertEquals(8, PACInventory.clampHotbarSlot(9));
    }

    @Test
    void craftingMenuKeepsItsGridSubjectStorageAndPlayerSlotsDisjoint() {
        assertEquals(0, PACCraftingMenu.RESULT_SLOT);
        assertEquals(1, PACCraftingMenu.CRAFTING_START);
        assertEquals(5, PACCraftingMenu.CRAFTING_END);
        assertEquals(5, PACCraftingMenu.SUBJECT_START);
        assertEquals(46, PACCraftingMenu.SUBJECT_END);
        assertEquals(46, PACCraftingMenu.PLAYER_MAIN_START);
        assertEquals(73, PACCraftingMenu.PLAYER_MAIN_END);
        assertEquals(73, PACCraftingMenu.PLAYER_HOTBAR_START);
        assertEquals(82, PACCraftingMenu.PLAYER_END);
        assertEquals(82, PACCraftingMenu.TOTAL_SLOTS);
    }

    @Test
    void schemaV2CanEncodeOnlyTheFirstThreeSelectedHotbarSlots() {
        assertEquals(8, PACMinecraftActionAdapter.hotbarActionChannel(0));
        assertEquals(9, PACMinecraftActionAdapter.hotbarActionChannel(1));
        assertEquals(10, PACMinecraftActionAdapter.hotbarActionChannel(2));
        assertEquals(-1, PACMinecraftActionAdapter.hotbarActionChannel(3));
        assertEquals(-1, PACMinecraftActionAdapter.hotbarActionChannel(8));
    }
}
