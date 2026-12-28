package com.absolutelynotxine.pac.minecraft;

import net.minecraft.core.NonNullList;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.SimpleContainer;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.crafting.CraftingRecipe;
import net.minecraft.world.item.crafting.Ingredient;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.inventory.AbstractContainerMenu;
import net.minecraft.world.inventory.CraftingContainer;
import net.minecraft.world.inventory.TransientCraftingContainer;
import net.minecraft.world.level.Level;
import net.minecraftforge.common.crafting.IShapedRecipe;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * Lets a subject craft only recipes that subject has personally learned through
 * by observing a nearby player's successful craft. The service never exposes or enumerates the hidden recipe book.
 */
public final class PACCraftingService {
    private static final int MAIN_STORAGE_SLOTS = PACInventory.MAIN_SLOT_COUNT;
    private static final int MAX_ASSIGNMENT_ATTEMPTS = 5000;

    private PACCraftingService() {
    }

    public static CraftResult craftLearnedRecipe(PACSubjectEntity subject, ResourceLocation recipeId) {
        if (subject == null || recipeId == null || !subject.isAlive()
                || !(subject.level() instanceof ServerLevel level)
                || !level.getServer().isSameThread()) {
            return CraftResult.failure("The subject is not available for crafting.");
        }
        if (!subject.hasLearnedCraftingRecipe(recipeId)) {
            return CraftResult.failure("This subject has not learned that recipe from a crafting demonstration.");
        }

        var recipeHolder = level.getRecipeManager().byKey(recipeId);
        if (recipeHolder.isEmpty() || !(recipeHolder.get() instanceof CraftingRecipe recipe)) {
            return CraftResult.failure("That learned recipe is no longer available in this world.");
        }
        if (!recipe.canCraftInDimensions(2, 2)) {
            return CraftResult.failure("That recipe requires a crafting table larger than 2x2.");
        }

        SimpleContainer inventory = subject.craftingInventoryContainer();
        CraftingContainer grid = new TransientCraftingContainer(new RecipeGridMenu(), 2, 2);
        int[] sourceSlots = new int[4];
        java.util.Arrays.fill(sourceSlots, -1);

        List<Placement> placements = createPlacements(recipe, inventory);
        if (placements == null || placements.isEmpty()) {
            return CraftResult.failure("The subject cannot resolve the demonstrated recipe's ingredients.");
        }

        placements.sort(Comparator.comparingInt(Placement::candidateCount));
        int[] usedCounts = new int[MAIN_STORAGE_SLOTS];
        int[] attempts = {0};
        if (!assignIngredients(placements, 0, inventory, usedCounts, sourceSlots, grid,
                recipe, level, attempts)) {
            return CraftResult.failure("The subject does not have the required ingredients.");
        }

        ItemStack output = recipe.assemble(grid, level.registryAccess());
        if (output.isEmpty()) {
            return CraftResult.failure("The learned recipe produced no item.");
        }
        NonNullList<ItemStack> remainders = recipe.getRemainingItems(grid);

        List<ItemStack> simulated = new ArrayList<>(MAIN_STORAGE_SLOTS);
        for (int slot = 0; slot < MAIN_STORAGE_SLOTS; slot++) {
            simulated.add(inventory.getItem(slot).copy());
        }

        for (int gridIndex = 0; gridIndex < sourceSlots.length; gridIndex++) {
            int sourceSlot = sourceSlots[gridIndex];
            if (sourceSlot < 0) continue;
            ItemStack stack = simulated.get(sourceSlot);
            if (stack.isEmpty()) {
                return CraftResult.failure("The subject's inventory changed before the craft could complete.");
            }
            stack.shrink(1);
            if (stack.isEmpty()) simulated.set(sourceSlot, ItemStack.EMPTY);
        }

        if (!insertAll(simulated, output.copy())) {
            return CraftResult.failure("There is not enough free inventory space for the crafted result.");
        }
        for (ItemStack remainder : remainders) {
            if (!remainder.isEmpty() && !insertAll(simulated, remainder.copy())) {
                return CraftResult.failure("There is not enough space for the recipe's returned containers.");
            }
        }

        // Commit only after ingredients, output and every remainder fit.
        for (int slot = 0; slot < MAIN_STORAGE_SLOTS; slot++) {
            inventory.setItem(slot, simulated.get(slot));
        }
        subject.recordCraftedRecipeUse(recipeId, output);
        return CraftResult.success(recipeId, output);
    }

    private static List<Placement> createPlacements(
            CraftingRecipe recipe,
            SimpleContainer inventory
    ) {
        List<Ingredient> ingredients = recipe.getIngredients();
        if (ingredients.isEmpty()) return null;

        List<Placement> placements = new ArrayList<>();
        if (recipe instanceof IShapedRecipe<?> shaped) {
            int width = shaped.getRecipeWidth();
            int height = shaped.getRecipeHeight();
            if (width < 1 || height < 1 || width > 2 || height > 2
                    || ingredients.size() != width * height) {
                return null;
            }
            for (int index = 0; index < ingredients.size(); index++) {
                Ingredient ingredient = ingredients.get(index);
                if (ingredient.getItems().length == 0) continue;
                int gridIndex = shapedGridIndex(index, width);
                placements.add(new Placement(gridIndex, ingredient,
                        countCandidates(ingredient, inventory)));
            }
        } else {
            int gridIndex = 0;
            for (Ingredient ingredient : ingredients) {
                if (ingredient.getItems().length == 0) continue;
                if (gridIndex >= 4) return null;
                placements.add(new Placement(gridIndex++, ingredient,
                        countCandidates(ingredient, inventory)));
            }
        }

        if (placements.size() > 4
                || placements.stream().anyMatch(placement -> placement.candidateCount() == 0)) {
            return null;
        }
        return placements;
    }

    static int shapedGridIndex(int recipeIngredientIndex, int recipeWidth) {
        if (recipeIngredientIndex < 0 || recipeWidth < 1 || recipeWidth > 2) {
            throw new IllegalArgumentException("A 2x2 shaped recipe requires a valid ingredient index and width.");
        }
        int row = recipeIngredientIndex / recipeWidth;
        int column = recipeIngredientIndex % recipeWidth;
        return row * 2 + column;
    }

    private static int countCandidates(Ingredient ingredient, SimpleContainer inventory) {
        int count = 0;
        for (int slot = 0; slot < MAIN_STORAGE_SLOTS; slot++) {
            ItemStack stack = inventory.getItem(slot);
            if (!stack.isEmpty() && ingredient.test(stack)) count++;
        }
        return count;
    }

    private static boolean assignIngredients(
            List<Placement> placements,
            int placementIndex,
            SimpleContainer inventory,
            int[] usedCounts,
            int[] sourceSlots,
            CraftingContainer grid,
            CraftingRecipe recipe,
            Level level,
            int[] attempts
    ) {
        if (placementIndex >= placements.size()) {
            return recipe.matches(grid, level);
        }
        if (attempts[0]++ >= MAX_ASSIGNMENT_ATTEMPTS) return false;

        Placement placement = placements.get(placementIndex);
        for (int sourceSlot = 0; sourceSlot < MAIN_STORAGE_SLOTS; sourceSlot++) {
            ItemStack stack = inventory.getItem(sourceSlot);
            if (stack.isEmpty() || usedCounts[sourceSlot] >= stack.getCount()
                    || !placement.ingredient().test(stack)) {
                continue;
            }

            usedCounts[sourceSlot]++;
            sourceSlots[placement.gridIndex()] = sourceSlot;
            ItemStack oneItem = stack.copy();
            oneItem.setCount(1);
            grid.setItem(placement.gridIndex(), oneItem);

            if (assignIngredients(placements, placementIndex + 1, inventory,
                    usedCounts, sourceSlots, grid, recipe, level, attempts)) {
                return true;
            }

            grid.setItem(placement.gridIndex(), ItemStack.EMPTY);
            sourceSlots[placement.gridIndex()] = -1;
            usedCounts[sourceSlot]--;
        }
        return false;
    }

    private static boolean insertAll(List<ItemStack> inventory, ItemStack stack) {
        if (stack.isEmpty()) return true;

        for (int slot = 0; slot < inventory.size() && !stack.isEmpty(); slot++) {
            ItemStack existing = inventory.get(slot);
            if (existing.isEmpty() || !ItemStack.isSameItemSameTags(existing, stack)) continue;
            int max = Math.min(existing.getMaxStackSize(), 64);
            int moved = Math.min(stack.getCount(), Math.max(0, max - existing.getCount()));
            if (moved > 0) {
                existing.grow(moved);
                stack.shrink(moved);
            }
        }

        for (int slot = 0; slot < inventory.size() && !stack.isEmpty(); slot++) {
            if (!inventory.get(slot).isEmpty()) continue;
            int moved = Math.min(stack.getCount(), Math.min(stack.getMaxStackSize(), 64));
            ItemStack placed = stack.copy();
            placed.setCount(moved);
            inventory.set(slot, placed);
            stack.shrink(moved);
        }
        return stack.isEmpty();
    }

    /**
     * Recipe-only owner for TransientCraftingContainer. It has no slots and
     * performs no gameplay actions; setChanged callbacks are intentionally inert.
     */
    private static final class RecipeGridMenu extends AbstractContainerMenu {
        private RecipeGridMenu() {
            super(null, -1);
        }

        @Override
        public ItemStack quickMoveStack(Player player, int index) {
            return ItemStack.EMPTY;
        }

        @Override
        public boolean stillValid(Player player) {
            return true;
        }
    }

    private record Placement(int gridIndex, Ingredient ingredient, int candidateCount) {
    }

    public record CraftResult(boolean crafted, ResourceLocation recipeId, ItemStack output, String message) {
        private static CraftResult failure(String message) {
            return new CraftResult(false, null, ItemStack.EMPTY, message);
        }

        private static CraftResult success(ResourceLocation recipeId, ItemStack output) {
            return new CraftResult(true, recipeId, output.copy(),
                    "Crafted " + output.getCount() + " " + output.getHoverName().getString() + ".");
        }
    }
}
