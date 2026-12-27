package com.absolutelynotxine.pac.minecraft;

import net.minecraft.world.entity.EquipmentSlot;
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
    void hotbarSelectionIsAlwaysBoundedToNineSlots() {
        assertEquals(0, PACInventory.clampHotbarSlot(-1));
        assertEquals(0, PACInventory.clampHotbarSlot(0));
        assertEquals(8, PACInventory.clampHotbarSlot(8));
        assertEquals(8, PACInventory.clampHotbarSlot(9));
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
