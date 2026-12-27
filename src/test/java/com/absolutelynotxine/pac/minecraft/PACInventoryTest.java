package com.absolutelynotxine.pac.minecraft;

import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACInventoryTest {
    @Test
    void inventoryStartsEmptyAndReportsItsContents() {
        PACInventory inventory = new PACInventory();
        assertEquals(0, inventory.occupiedSlots());
        assertEquals(0, inventory.itemCount());
        assertEquals("empty", inventory.describeContents());
    }

    @Test
    void insertedStacksMergeAndRemainInspectable() {
        PACInventory inventory = new PACInventory();
        assertEquals(3, inventory.insert(new ItemStack(Items.STONE, 2)));
        assertEquals(4, inventory.insert(new ItemStack(Items.STONE, 2)) + 1);
        assertEquals(4, inventory.itemCount());
        assertEquals(1, inventory.occupiedSlots());
        assertTrue(inventory.describeContents().contains("4 stone"));
    }
}
