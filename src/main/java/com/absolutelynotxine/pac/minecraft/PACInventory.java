package com.absolutelynotxine.pac.minecraft;

import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;
import net.minecraft.tags.BlockTags;
import net.minecraft.world.SimpleContainer;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.ShieldItem;

/**
 * Player-shaped persistent inventory:
 * 0..8 hotbar, 9..35 main inventory, 36..39 armour (feet to head),
 * 40 offhand. The final four menu cells are intentionally unused.
 *
 * Equipment is mirrored onto the LivingEntity's real equipment slots so
 * armour attributes, held-item queries and offhand checks use vanilla paths.
 */
public final class PACInventory {
    public static final int HOTBAR_SIZE = 9;
    public static final int MAIN_INVENTORY_SIZE = 27;
    public static final int MAIN_SLOT_COUNT = HOTBAR_SIZE + MAIN_INVENTORY_SIZE;
    /** Backwards-compatible alias for the traditional 36 main slots. */
    public static final int SLOT_COUNT = MAIN_SLOT_COUNT;
    public static final int ARMOUR_SLOT_START = MAIN_SLOT_COUNT;
    public static final int OFFHAND_SLOT = ARMOUR_SLOT_START + 4;
    public static final int STORAGE_SLOT_COUNT = OFFHAND_SLOT + 1;
    public static final int MENU_SLOT_COUNT = 45;
    public static final int DEFAULT_HOTBAR_SLOT = 0;

    private final PACSubjectEntity owner;
    private final SimpleContainer slots;
    private int selectedHotbarSlot = DEFAULT_HOTBAR_SLOT;
    private boolean loading;

    public PACInventory(PACSubjectEntity owner) {
        this.owner = owner;
        this.slots = new SimpleContainer(MENU_SLOT_COUNT) {
            @Override
            public boolean stillValid(Player player) {
                return PACInventory.this.owner != null
                        && PACInventory.this.owner.isAlive()
                        && !PACInventory.this.owner.isRemoved()
                        && PACInventory.this.owner.level() == player.level()
                        && PACInventory.this.owner.distanceToSqr(player) <= 64.0D;
            }

            @Override
            public boolean canPlaceItem(int slot, ItemStack stack) {
                if (slot < 0 || slot >= STORAGE_SLOT_COUNT || stack == null || stack.isEmpty()) {
                    return false;
                }
                if (slot < MAIN_SLOT_COUNT || slot == OFFHAND_SLOT) return true;
                EquipmentSlot target = equipmentSlotForContainerIndex(slot);
                return target != null && stack.canEquip(target, PACInventory.this.owner);
            }

            @Override
            public void setChanged() {
                super.setChanged();
                if (!PACInventory.this.loading) {
                    PACInventory.this.syncEquipmentToEntity();
                }
            }
        };
    }

    public static boolean isHotbarSlot(int slot) {
        return slot >= 0 && slot < HOTBAR_SIZE;
    }

    public static boolean isMainInventorySlot(int slot) {
        return slot >= HOTBAR_SIZE && slot < MAIN_SLOT_COUNT;
    }

    public static EquipmentSlot equipmentSlotForContainerIndex(int slot) {
        return switch (slot) {
            case ARMOUR_SLOT_START -> EquipmentSlot.FEET;
            case ARMOUR_SLOT_START + 1 -> EquipmentSlot.LEGS;
            case ARMOUR_SLOT_START + 2 -> EquipmentSlot.CHEST;
            case ARMOUR_SLOT_START + 3 -> EquipmentSlot.HEAD;
            case OFFHAND_SLOT -> EquipmentSlot.OFFHAND;
            default -> null;
        };
    }

    public static int clampHotbarSlot(int slot) {
        return Math.max(0, Math.min(HOTBAR_SIZE - 1, slot));
    }

    private void syncEquipmentToEntity() {
        if (owner == null || owner.isRemoved()) return;
        for (int slot = ARMOUR_SLOT_START; slot <= OFFHAND_SLOT; slot++) {
            EquipmentSlot equipmentSlot = equipmentSlotForContainerIndex(slot);
            owner.setItemSlot(equipmentSlot, slots.getItem(slot));
        }
        owner.setItemSlot(EquipmentSlot.MAINHAND, slots.getItem(selectedHotbarSlot));
    }

    private void syncEquipmentFromEntity() {
        for (int slot = ARMOUR_SLOT_START; slot <= OFFHAND_SLOT; slot++) {
            EquipmentSlot equipmentSlot = equipmentSlotForContainerIndex(slot);
            slots.setItem(slot, owner.getItemBySlot(equipmentSlot));
        }
        slots.setItem(selectedHotbarSlot, owner.getItemBySlot(EquipmentSlot.MAINHAND));
    }

    public void selectHotbarSlot(int slot) {
        selectedHotbarSlot = clampHotbarSlot(slot);
        syncEquipmentToEntity();
    }

    public int selectedHotbarSlot() {
        return selectedHotbarSlot;
    }

    public ItemStack selectedStack() {
        return slots.getItem(selectedHotbarSlot);
    }

    public ItemStack offhandStack() {
        return slots.getItem(OFFHAND_SLOT);
    }

    /**
     * Equips discovered armour into empty body slots and a discovered shield into
     * an empty offhand. Existing equipment is never replaced, and all moved
     * stacks remain inside this subject's private inventory.
     */
    public int equipAvailableDefensiveGear() {
        if (owner == null || owner.isRemoved() || owner.level().isClientSide) return 0;

        int equipped = 0;
        for (int armourSlot = ARMOUR_SLOT_START; armourSlot < OFFHAND_SLOT; armourSlot++) {
            if (!slots.getItem(armourSlot).isEmpty()) continue;
            EquipmentSlot target = equipmentSlotForContainerIndex(armourSlot);
            int sourceSlot = findArmourSource(target);
            if (sourceSlot >= 0 && moveOneToEquipment(sourceSlot, armourSlot)) {
                equipped++;
            }
        }

        if (slots.getItem(OFFHAND_SLOT).isEmpty()) {
            int shieldSource = findShieldSource();
            if (shieldSource >= 0 && moveOneToEquipment(shieldSource, OFFHAND_SLOT)) {
                equipped++;
            }
        }
        return equipped;
    }

    static boolean isAutomaticShieldCandidate(ItemStack stack) {
        return stack != null && !stack.isEmpty()
                && isAutomaticShieldItemClass(stack.getItem().getClass());
    }

    static boolean isAutomaticShieldItemClass(Class<?> itemType) {
        return itemType != null && ShieldItem.class.isAssignableFrom(itemType);
    }

    private int findArmourSource(EquipmentSlot target) {
        for (int slot = 0; slot < MAIN_SLOT_COUNT; slot++) {
            ItemStack candidate = slots.getItem(slot);
            if (!candidate.isEmpty() && candidate.canEquip(target, owner)) return slot;
        }
        return -1;
    }

    private int findShieldSource() {
        for (int slot = 0; slot < MAIN_SLOT_COUNT; slot++) {
            if (isAutomaticShieldCandidate(slots.getItem(slot))) return slot;
        }
        return -1;
    }

    private boolean moveOneToEquipment(int sourceSlot, int targetSlot) {
        if (sourceSlot < 0 || sourceSlot >= MAIN_SLOT_COUNT
                || targetSlot < ARMOUR_SLOT_START || targetSlot > OFFHAND_SLOT
                || !slots.getItem(targetSlot).isEmpty()) {
            return false;
        }
        ItemStack source = slots.getItem(sourceSlot);
        if (source.isEmpty()) return false;
        EquipmentSlot equipmentSlot = equipmentSlotForContainerIndex(targetSlot);
        if (equipmentSlot == EquipmentSlot.OFFHAND) {
            if (!isAutomaticShieldCandidate(source)) return false;
        } else if (!source.canEquip(equipmentSlot, owner)) {
            return false;
        }

        ItemStack moved = source.split(1);
        if (source.isEmpty()) slots.setItem(sourceSlot, ItemStack.EMPTY);
        else slots.setChanged();
        slots.setItem(targetSlot, moved);
        slots.setChanged();
        return true;
    }

    public boolean canAccept(ItemStack stack) {
        if (stack == null || stack.isEmpty()) return false;
        for (int slot = 0; slot < MAIN_SLOT_COUNT; slot++) {
            ItemStack current = slots.getItem(slot);
            if (current.isEmpty()) return true;
            if (ItemStack.isSameItemSameTags(current, stack)
                    && current.getCount() < Math.min(current.getMaxStackSize(), slots.getMaxStackSize())) {
                return true;
            }
        }
        return false;
    }

    /** Inserts only into the main 36 slots; equipment is never used as overflow storage. */
    public int insert(ItemStack stack) {
        if (stack == null || stack.isEmpty()) return 0;
        ItemStack remainder = stack.copy();
        int originalCount = remainder.getCount();

        for (int slot = 0; slot < MAIN_SLOT_COUNT && !remainder.isEmpty(); slot++) {
            ItemStack current = slots.getItem(slot);
            if (current.isEmpty() || !ItemStack.isSameItemSameTags(current, remainder)) continue;
            int limit = Math.min(current.getMaxStackSize(), slots.getMaxStackSize());
            int moved = Math.min(remainder.getCount(), Math.max(0, limit - current.getCount()));
            if (moved > 0) {
                current.grow(moved);
                remainder.shrink(moved);
                slots.setChanged();
            }
        }

        for (int slot = 0; slot < MAIN_SLOT_COUNT && !remainder.isEmpty(); slot++) {
            if (!slots.getItem(slot).isEmpty()) continue;
            int moved = Math.min(remainder.getCount(), Math.min(remainder.getMaxStackSize(), slots.getMaxStackSize()));
            ItemStack placed = remainder.copy();
            placed.setCount(moved);
            slots.setItem(slot, placed);
            remainder.shrink(moved);
        }
        return originalCount - remainder.getCount();
    }

    public int occupiedSlots() {
        int occupied = 0;
        for (int slot = 0; slot < STORAGE_SLOT_COUNT; slot++) {
            if (!slots.getItem(slot).isEmpty()) occupied++;
        }
        return occupied;
    }

    public int itemCount() {
        int count = 0;
        for (int slot = 0; slot < STORAGE_SLOT_COUNT; slot++) {
            count += slots.getItem(slot).getCount();
        }
        return count;
    }

    public ItemStack getItem(int slot) {
        return slot >= 0 && slot < STORAGE_SLOT_COUNT ? slots.getItem(slot) : ItemStack.EMPTY;
    }

    /** The backing menu container exposes main inventory plus equipment slots. */
    SimpleContainer container() {
        return slots;
    }

    /**
     * Counts the material classes used by PAC Lab. The selected hotbar stack is
     * already one of slots 0..8 and is therefore counted exactly once.
     */
    public int countMaterial(int materialSlot) {
        if (materialSlot < 0 || materialSlot > 2) {
            throw new IllegalArgumentException("material slot must be 0, 1 or 2");
        }
        int count = 0;
        for (int slot = 0; slot < MAIN_SLOT_COUNT; slot++) {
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

    /** Compact English inventory summary with equipment called out separately. */
    public String describeContents() {
        java.util.List<String> visible = new java.util.ArrayList<>();
        int additional = 0;
        for (int slot = 0; slot < STORAGE_SLOT_COUNT; slot++) {
            ItemStack stack = slots.getItem(slot);
            if (stack.isEmpty()) continue;
            if (visible.size() >= 7) {
                additional++;
                continue;
            }
            String itemName = BuiltInRegistries.ITEM.getKey(stack.getItem())
                    .getPath().replace('_', ' ');
            String prefix = switch (slot) {
                case ARMOUR_SLOT_START -> "feet: ";
                case ARMOUR_SLOT_START + 1 -> "legs: ";
                case ARMOUR_SLOT_START + 2 -> "chest: ";
                case ARMOUR_SLOT_START + 3 -> "head: ";
                case OFFHAND_SLOT -> "offhand: ";
                default -> "";
            };
            visible.add(prefix + stack.getCount() + " " + itemName);
        }
        if (visible.isEmpty()) return "empty";
        String summary = String.join(", ", visible);
        return additional > 0 ? summary + ", and " + additional + " more stacks" : summary;
    }

    public void save(CompoundTag entityTag) {
        entityTag.putInt("pac_selected_hotbar_slot", selectedHotbarSlot);
        ListTag list = new ListTag();
        for (int slot = 0; slot < MAIN_SLOT_COUNT; slot++) {
            ItemStack stack = slots.getItem(slot);
            if (stack.isEmpty()) continue;
            CompoundTag itemTag = stack.save(new CompoundTag());
            itemTag.putByte("Slot", (byte) slot);
            list.add(itemTag);
        }
        entityTag.put("pac_inventory", list);
    }

    public void load(CompoundTag entityTag) {
        loading = true;
        slots.clearContent();
        selectedHotbarSlot = clampHotbarSlot(entityTag.contains("pac_selected_hotbar_slot")
                ? entityTag.getInt("pac_selected_hotbar_slot") : DEFAULT_HOTBAR_SLOT);

        ListTag list = entityTag.getList("pac_inventory", Tag.TAG_COMPOUND);
        for (int index = 0; index < list.size(); index++) {
            CompoundTag itemTag = list.getCompound(index);
            int slot = Byte.toUnsignedInt(itemTag.getByte("Slot"));
            // Older saves contain only slots 0..35. New equipment is restored
            // from vanilla LivingEntity equipment NBT, not duplicated here.
            if (slot < MAIN_SLOT_COUNT) {
                slots.setItem(slot, ItemStack.of(itemTag));
            }
        }

        // super.readAdditionalSaveData has already restored real armour/offhand.
        syncEquipmentFromEntity();
        loading = false;
        syncEquipmentToEntity();
    }
}
