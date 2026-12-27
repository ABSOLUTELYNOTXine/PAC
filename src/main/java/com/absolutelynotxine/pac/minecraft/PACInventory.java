package com.absolutelynotxine.pac.minecraft;

import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.tags.BlockTags;
import net.minecraft.world.item.BlockItem;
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

    /**
     * Counts inventory items by the three material channels used by PAC Lab:
     * 0 = stone + ores, 1 = wood, 2 = sand.
     */
    public int countMaterial(int materialSlot) {
        if (materialSlot < 0 || materialSlot > 2) {
            throw new IllegalArgumentException("material slot must be 0, 1 or 2");
        }
        int count = 0;
        for (int slot = 0; slot < SLOT_COUNT; slot++) {
            ItemStack stack = slots.getItem(slot);
            if (!(stack.getItem() instanceof BlockItem blockItem)) continue;
            var state = blockItem.getBlock().defaultBlockState();
            boolean matches = switch (materialSlot) {
                case 0 -> isStone(state) || isOre(state);
                case 1 -> state.is(BlockTags.LOGS) || state.is(BlockTags.PLANKS);
                case 2 -> state.is(BlockTags.SAND);
                default -> false;
            };
            if (matches) count += stack.getCount();
        }
        return count;
    }

    private static boolean isStone(net.minecraft.world.level.block.state.BlockState state) {
        return state.is(BlockTags.BASE_STONE_OVERWORLD)
                || state.is(BlockTags.BASE_STONE_NETHER)
                || state.is(net.minecraft.world.level.block.Blocks.COBBLESTONE)
                || state.is(net.minecraft.world.level.block.Blocks.COBBLED_DEEPSLATE)
                || state.is(net.minecraft.world.level.block.Blocks.BLACKSTONE);
    }

    private static boolean isOre(net.minecraft.world.level.block.state.BlockState state) {
        return state.is(BlockTags.COAL_ORES)
                || state.is(BlockTags.COPPER_ORES)
                || state.is(BlockTags.DIAMOND_ORES)
                || state.is(BlockTags.EMERALD_ORES)
                || state.is(BlockTags.GOLD_ORES)
                || state.is(BlockTags.IRON_ORES)
                || state.is(BlockTags.LAPIS_ORES)
                || state.is(BlockTags.REDSTONE_ORES);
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
