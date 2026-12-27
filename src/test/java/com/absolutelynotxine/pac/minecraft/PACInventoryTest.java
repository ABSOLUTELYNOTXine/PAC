package com.absolutelynotxine.pac.minecraft;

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
}
