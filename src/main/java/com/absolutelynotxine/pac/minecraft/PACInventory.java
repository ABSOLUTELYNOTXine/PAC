package com.absolutelynotxine.pac.minecraft;

import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;
import net.minecraft.world.SimpleContainer;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.ItemStack;

/** Persistent 36-slot main inventory owned by one PAC subject. */
public final class PACInventory {
    public static final int SLOT_COUNT = 36;
    private final PACSubjectEntity owner;
    private final SimpleContainer slots;

    public PACInventory(PACSubjectEntity owner) {
        this.owner = owner;
        this.slots = new SimpleContainer(SLOT_COUNT) {
            @Override
            public boolean stillValid(Player player) {
                return PACInventory.this.owner != null
                        && PACInventory.this.owner.isAlive()
                        && !PACInventory.this.owner.isRemoved()
                        && PACInventory.this.owner.level() == player.level()
                        && PACInventory.this.owner.distanceToSqr(player) <= 64.0D;
            }
        };
    }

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

    /** The backing container is exposed only to the server-side subject menu. */
    SimpleContainer container() {
        return slots;
    }

    /** Compact English, registry-based inventory summary for inspection and dialogue. */
    public String describeContents() {
        java.util.List<String> visible = new java.util.ArrayList<>();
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
            if (slot < SLOT_COUNT) {
                slots.setItem(slot, ItemStack.of(itemTag));
            }
        }
    }
}
