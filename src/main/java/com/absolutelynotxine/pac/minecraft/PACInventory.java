package com.absolutelynotxine.pac.minecraft;

import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;
import net.minecraft.world.SimpleContainer;
import net.minecraft.world.item.ItemStack;

import java.util.ArrayList;
import java.util.List;

/** Persistent 36-slot main inventory for one PAC subject. */
public final class PACInventory {
    public static final int SLOT_COUNT = 36;

    private final SimpleContainer slots = new SimpleContainer(SLOT_COUNT);

    public boolean canAccept(ItemStack stack) {
        if (stack == null || stack.isEmpty()) return false;
        for (int slot = 0; slot < SLOT_COUNT; slot++) {
            ItemStack current = slots.getItem(slot);
            if (current.isEmpty()) return true;
            if (ItemStack.isSameItemSameTags(current, stack)
                    && current.getCount() < Math.min(current.getMaxStackSize(), slots.getMaxStackSize())) {
                return true;
            }
        }
        return false;
    }

    /** Inserts a copy of the supplied stack and returns the accepted item count. */
    public int insert(ItemStack stack) {
        if (stack == null || stack.isEmpty()) return 0;
        ItemStack remainder = slots.addItem(stack.copy());
        return stack.getCount() - remainder.getCount();
    }

    public int occupiedSlots() {
        int occupied = 0;
        for (int slot = 0; slot < SLOT_COUNT; slot++) {
            if (!slots.getItem(slot).isEmpty()) occupied++;
        }
        return occupied;
    }

    public int itemCount() {
        int count = 0;
        for (int slot = 0; slot < SLOT_COUNT; slot++) {
            count += slots.getItem(slot).getCount();
        }
        return count;
    }

    public ItemStack getItem(int slot) {
        return slots.getItem(slot);
    }

    /** Compact English, registry-based inventory summary for inspection and dialogue. */
    public String describeContents() {
        List<String> visible = new ArrayList<>();
        int additional = 0;
        for (int slot = 0; slot < SLOT_COUNT; slot++) {
            ItemStack stack = slots.getItem(slot);
            if (stack.isEmpty()) continue;
            if (visible.size() >= 5) {
                additional++;
                continue;
            }
            String itemName = BuiltInRegistries.ITEM.getKey(stack.getItem())
                    .getPath().replace('_', ' ');
            visible.add(stack.getCount() + " " + itemName);
        }
        if (visible.isEmpty()) return "empty";
        String summary = String.join(", ", visible);
        return additional > 0 ? summary + ", and " + additional + " more stacks" : summary;
    }

    public void save(CompoundTag entityTag) {
        ListTag list = new ListTag();
        for (int slot = 0; slot < SLOT_COUNT; slot++) {
            ItemStack stack = slots.getItem(slot);
            if (stack.isEmpty()) continue;
            CompoundTag itemTag = stack.save(new CompoundTag());
            itemTag.putByte("Slot", (byte) slot);
            list.add(itemTag);
        }
        entityTag.put("pac_inventory", list);
    }

    public void load(CompoundTag entityTag) {
        slots.clearContent();
        ListTag list = entityTag.getList("pac_inventory", Tag.TAG_COMPOUND);
        for (int index = 0; index < list.size(); index++) {
            CompoundTag itemTag = list.getCompound(index);
            int slot = Byte.toUnsignedInt(itemTag.getByte("Slot"));
            if (slot >= 0 && slot < SLOT_COUNT) {
                slots.setItem(slot, ItemStack.of(itemTag));
            }
        }
    }
}
