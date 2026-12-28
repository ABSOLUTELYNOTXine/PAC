package com.absolutelynotxine.pac.minecraft;

import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.SimpleContainer;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.item.ArmorItem;
import net.minecraft.world.item.AxeItem;
import net.minecraft.world.item.HoeItem;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.PickaxeItem;
import net.minecraft.world.item.ShieldItem;
import net.minecraft.world.item.ShovelItem;
import net.minecraft.world.item.SwordItem;
import net.minecraft.world.item.crafting.CraftingRecipe;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * A deliberately bounded self-maintenance policy.
 *
 * It considers only recipes recorded in this subject's own autobiographical
 * memory and only produces useful equipment/tools that the subject currently
 * lacks. It does not inspect or enumerate the vanilla recipe book.
 */
public final class PACCraftingPlanner {
    private static final int MAX_LEARNED_RECIPES_TO_CONSIDER = 64;
    private static final int MAX_RECIPES_TO_ATTEMPT_PER_DECISION = 8;

    private PACCraftingPlanner() {
    }

    /**
     * Attempts one privately learned equipment/tool recipe. Ingredients,
     * remainders, output capacity and the final inventory commit are handled
     * transactionally by PACCraftingService.
     */
    public static boolean craftOneUsefulLearnedGearItem(
            PACSubjectEntity subject,
            ServerLevel level
    ) {
        if (subject == null || level == null || !subject.isAlive()
                || subject.level() != level || !level.getServer().isSameThread()) {
            return false;
        }

        SimpleContainer inventory = subject.craftingInventoryContainer();
        List<Candidate> candidates = new ArrayList<>();
        for (ResourceLocation recipeId : subject.learnedCraftingRecipeIds()) {
            var holder = level.getRecipeManager().byKey(recipeId);
            if (holder.isEmpty() || !(holder.get() instanceof CraftingRecipe recipe)
                    || !recipe.canCraftInDimensions(2, 2)) {
                continue;
            }
            ItemStack output = recipe.getResultItem(level.registryAccess());
            if (output.isEmpty()) continue;
            int priority = priorityForItemClass(output.getItem().getClass());
            if (priority <= 0 || !isCurrentlyUseful(subject, inventory, output)) continue;
            candidates.add(new Candidate(recipeId, priority));
        }

        candidates.sort(Comparator.comparingInt(Candidate::priority).reversed()
                .thenComparing(candidate -> candidate.recipeId().toString()));
        int attempts = Math.min(MAX_RECIPES_TO_ATTEMPT_PER_DECISION, candidates.size());
        for (int index = 0; index < attempts; index++) {
            if (PACCraftingService.craftLearnedRecipe(
                    subject, candidates.get(index).recipeId()).crafted()) {
                return true;
            }
        }
        return false;
    }

    /** Pure item-type priority used by deterministic policy tests. */
    static int priorityForItemClass(Class<?> itemType) {
        if (itemType == null) return 0;
        if (ArmorItem.class.isAssignableFrom(itemType)) return 100;
        if (ShieldItem.class.isAssignableFrom(itemType)) return 90;
        if (PickaxeItem.class.isAssignableFrom(itemType)) return 80;
        if (SwordItem.class.isAssignableFrom(itemType)) return 75;
        if (AxeItem.class.isAssignableFrom(itemType)) return 70;
        if (ShovelItem.class.isAssignableFrom(itemType)) return 60;
        if (HoeItem.class.isAssignableFrom(itemType)) return 45;
        return 0;
    }

    private static boolean isCurrentlyUseful(
            PACSubjectEntity subject,
            SimpleContainer inventory,
            ItemStack output
    ) {
        Item item = output.getItem();
        if (item instanceof ArmorItem) {
            for (int slotIndex = PACInventory.ARMOUR_SLOT_START;
                 slotIndex < PACInventory.OFFHAND_SLOT; slotIndex++) {
                EquipmentSlot target = PACInventory.equipmentSlotForContainerIndex(slotIndex);
                if (!output.canEquip(target, subject) || !inventory.getItem(slotIndex).isEmpty()) {
                    continue;
                }
                boolean sameSlotItemAlreadyCarried = false;
                for (int source = 0; source < PACInventory.MAIN_SLOT_COUNT; source++) {
                    ItemStack carried = inventory.getItem(source);
                    if (!carried.isEmpty() && carried.canEquip(target, subject)) {
                        sameSlotItemAlreadyCarried = true;
                        break;
                    }
                }
                if (!sameSlotItemAlreadyCarried) return true;
            }
            return false;
        }

        if (item instanceof ShieldItem) {
            if (!inventory.getItem(PACInventory.OFFHAND_SLOT).isEmpty()) return false;
        }

        int priority = priorityForItemClass(item.getClass());
        for (int slot = 0; slot < PACInventory.STORAGE_SLOT_COUNT; slot++) {
            ItemStack carried = inventory.getItem(slot);
            if (!carried.isEmpty()
                    && priorityForItemClass(carried.getItem().getClass()) == priority) {
                return false;
            }
        }
        return priority > 0;
    }

    private record Candidate(ResourceLocation recipeId, int priority) {
    }
}
