package com.absolutelynotxine.pac.minecraft;

import net.minecraft.core.NonNullList;
import net.minecraft.network.FriendlyByteBuf;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.entity.player.Inventory;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.inventory.AbstractContainerMenu;
import net.minecraft.world.inventory.CraftingContainer;
import net.minecraft.world.inventory.ResultContainer;
import net.minecraft.world.item.crafting.RecipeType;
import net.minecraft.world.inventory.Slot;
import net.minecraft.world.inventory.TransientCraftingContainer;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.crafting.CraftingRecipe;
import net.minecraft.world.level.Level;

import java.util.Optional;

/**
 * A real 2x2 crafting grid backed by one subject's persistent 41-slot inventory.
 * The player can demonstrate recipes using the subject's stored ingredients.
 * Successful crafts are remembered by that subject only.
 */
public final class PACCraftingMenu extends AbstractContainerMenu {
    public static final int RESULT_SLOT = 0;
    public static final int CRAFTING_START = 1;
    public static final int CRAFTING_END = 5;
    public static final int SUBJECT_START = CRAFTING_END;
    public static final int SUBJECT_END = SUBJECT_START + PACInventory.STORAGE_SLOT_COUNT;
    public static final int PLAYER_MAIN_START = SUBJECT_END;
    public static final int PLAYER_MAIN_END = PLAYER_MAIN_START + 27;
    public static final int PLAYER_HOTBAR_START = PLAYER_MAIN_END;
    public static final int PLAYER_END = PLAYER_HOTBAR_START + 9;
    public static final int TOTAL_SLOTS = PLAYER_END;

    private final Player player;
    private final PACSubjectEntity subject;
    private final Level level;
    private final CraftingContainer craftSlots;
    private final ResultContainer resultSlots = new ResultContainer();
    private CraftingRecipe currentRecipe;
    private boolean consumingResult;

    public PACCraftingMenu(int containerId, Inventory playerInventory, FriendlyByteBuf extraData) {
        this(containerId, playerInventory, resolveSubject(playerInventory, extraData.readVarInt()));
    }

    public PACCraftingMenu(int containerId, Inventory playerInventory, PACSubjectEntity subject) {
        super(PACMenus.SUBJECT_CRAFTING.get(), containerId);
        if (subject == null) {
            throw new IllegalArgumentException("A PAC subject is required for its crafting menu.");
        }
        this.player = playerInventory.player;
        this.subject = subject;
        this.level = player.level();
        this.craftSlots = new TransientCraftingContainer(this, 2, 2);

        addSlot(new Slot(resultSlots, 0, 128, 34) {
            @Override
            public boolean mayPlace(ItemStack stack) {
                return false;
            }

            @Override
            public boolean mayPickup(Player player) {
                return !getItem().isEmpty();
            }

            @Override
            public void onTake(Player player, ItemStack stack) {
                consumeCraftingInputs(player, stack);
            }
        });

        addSlot(new Slot(craftSlots, 0, 30, 24));
        addSlot(new Slot(craftSlots, 1, 48, 24));
        addSlot(new Slot(craftSlots, 2, 30, 42));
        addSlot(new Slot(craftSlots, 3, 48, 42));

        var subjectContainer = subject.craftingInventoryContainer();
        for (int index = 0; index < PACInventory.STORAGE_SLOT_COUNT; index++) {
            final int slotIndex = index;
            int x;
            int y;
            if (index < PACInventory.MAIN_SLOT_COUNT) {
                int visualRow = index < PACInventory.HOTBAR_SIZE
                        ? 3 : (index - PACInventory.HOTBAR_SIZE) / 9;
                int column = index < PACInventory.HOTBAR_SIZE
                        ? index : (index - PACInventory.HOTBAR_SIZE) % 9;
                x = 8 + column * 18;
                y = 90 + visualRow * 18;
            } else {
                x = 196;
                y = 90 + (index - PACInventory.ARMOUR_SLOT_START) * 18;
            }

            addSlot(new Slot(subjectContainer, index, x, y) {
                @Override
                public boolean mayPlace(ItemStack stack) {
                    return subjectContainer.canPlaceItem(slotIndex, stack);
                }
            });
        }

        // Player main inventory (27) and hotbar (9).
        for (int row = 0; row < 3; row++) {
            for (int column = 0; column < 9; column++) {
                addSlot(new Slot(playerInventory, 9 + row * 9 + column,
                        8 + column * 18, 190 + row * 18));
            }
        }
        for (int column = 0; column < 9; column++) {
            addSlot(new Slot(playerInventory, column, 8 + column * 18, 244));
        }

        updateCraftingResult();
    }

    private static PACSubjectEntity resolveSubject(Inventory playerInventory, int entityId) {
        var entity = playerInventory.player.level().getEntity(entityId);
        if (entity instanceof PACSubjectEntity subject) return subject;
        throw new IllegalStateException("The crafting menu's PAC subject is not present in this client level.");
    }

    public PACSubjectEntity subject() {
        return subject;
    }

    @Override
    public void slotsChanged(net.minecraft.world.Container container) {
        super.slotsChanged(container);
        if (!level.isClientSide && container == craftSlots && !consumingResult) {
            updateCraftingResult();
        }
    }

    private void updateCraftingResult() {
        if (level.isClientSide) return;
        Optional<CraftingRecipe> match = level.getRecipeManager()
                .getRecipeFor(RecipeType.CRAFTING, craftSlots, level);
        currentRecipe = match.orElse(null);
        ItemStack result = currentRecipe == null
                ? ItemStack.EMPTY
                : currentRecipe.assemble(craftSlots, level.registryAccess());
        resultSlots.setItem(0, result);
        resultSlots.setRecipeUsed(currentRecipe);
    }

    private void consumeCraftingInputs(Player player, ItemStack craftedStack) {
        if (level.isClientSide || currentRecipe == null || consumingResult) return;
        consumingResult = true;
        CraftingRecipe craftedRecipe = currentRecipe;
        NonNullList<ItemStack> remainingItems = craftedRecipe.getRemainingItems(craftSlots);
        subject.rememberCraftingRecipe(craftedRecipe.getId(), craftedStack);

        for (int index = 0; index < craftSlots.getContainerSize(); index++) {
            ItemStack input = craftSlots.getItem(index).copy();
            if (!input.isEmpty()) {
                input.shrink(1);
                if (input.isEmpty()) input = ItemStack.EMPTY;
            }

            ItemStack remainder = remainingItems.get(index).copy();
            if (!remainder.isEmpty()) {
                if (input.isEmpty()) {
                    input = remainder;
                    remainder = ItemStack.EMPTY;
                } else if (ItemStack.isSameItemSameTags(input, remainder)) {
                    int room = Math.max(0, input.getMaxStackSize() - input.getCount());
                    int moved = Math.min(room, remainder.getCount());
                    if (moved > 0) {
                        input.grow(moved);
                        remainder.shrink(moved);
                    }
                }
            }

            craftSlots.setItem(index, input);
            if (!remainder.isEmpty()) returnRemainderToStorageOrPlayer(remainder, player);
        }

        resultSlots.setRecipeUsed(craftedRecipe);
        consumingResult = false;
        currentRecipe = null;
        updateCraftingResult();
    }

    private void returnRemainderToStorageOrPlayer(ItemStack remainder, Player player) {
        int accepted = subject.insertCraftingRemainder(remainder);
        if (accepted > 0) remainder.shrink(accepted);
        if (remainder.isEmpty()) return;

        if (!player.getInventory().add(remainder)) {
            player.drop(remainder, false);
        }
    }

    @Override
    public ItemStack quickMoveStack(Player player, int index) {
        if (index < 0 || index >= slots.size()) return ItemStack.EMPTY;
        Slot slot = slots.get(index);
        if (slot == null || !slot.hasItem()) return ItemStack.EMPTY;

        ItemStack stack = slot.getItem();
        ItemStack original = stack.copy();

        if (index == RESULT_SLOT) {
            // Result clicks craft exactly once and preserve the recipe's
            // remaining-item semantics. Shift-click batching is not enabled.
            return ItemStack.EMPTY;
        } else if (index >= CRAFTING_START && index < CRAFTING_END) {
            if (!moveItemStackTo(stack, SUBJECT_START, SUBJECT_END, false)) {
                return ItemStack.EMPTY;
            }
        } else if (index >= SUBJECT_START && index < SUBJECT_END) {
            if (!moveItemStackTo(stack, PLAYER_MAIN_START, PLAYER_END, false)) {
                return ItemStack.EMPTY;
            }
        } else if (index >= PLAYER_MAIN_START && index < PLAYER_END) {
            if (!moveItemStackTo(stack, SUBJECT_START, SUBJECT_END, false)) {
                return ItemStack.EMPTY;
            }
        } else {
            return ItemStack.EMPTY;
        }

        if (stack.isEmpty()) {
            slot.set(ItemStack.EMPTY);
        } else {
            slot.setChanged();
        }

        if (stack.getCount() == original.getCount()) return ItemStack.EMPTY;
        if (index != RESULT_SLOT) slot.onTake(player, stack);
        return original;
    }

    @Override
    public boolean stillValid(Player player) {
        return subject.isAlive()
                && !subject.isRemoved()
                && subject.level() == player.level()
                && subject.distanceToSqr(player) <= 64.0D;
    }

    @Override
    public void removed(Player player) {
        super.removed(player);
        if (level.isClientSide) return;

        for (int index = 0; index < craftSlots.getContainerSize(); index++) {
            ItemStack remaining = craftSlots.removeItemNoUpdate(index);
            if (remaining.isEmpty()) continue;
            returnRemainderToStorageOrPlayer(remaining, player);
        }
        resultSlots.clearContent();
        currentRecipe = null;
    }
}
