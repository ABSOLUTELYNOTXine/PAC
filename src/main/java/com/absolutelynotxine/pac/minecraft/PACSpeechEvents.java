package com.absolutelynotxine.pac.minecraft;

import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.inventory.CraftingContainer;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.crafting.RecipeType;
import net.minecraftforge.event.ServerChatEvent;
import net.minecraftforge.event.entity.EntityLeaveLevelEvent;
import net.minecraftforge.event.entity.player.PlayerEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;

/** Routes local player chat and records individually visible crafting demonstrations. */
public final class PACSpeechEvents {
    private static final double CRAFT_DEMONSTRATION_RANGE = 8.0D;

    @SubscribeEvent
    public void onEntityLeaveLevel(EntityLeaveLevelEvent event) {
        if (event.getEntity() instanceof PACSubjectEntity subject
                && event.getLevel() instanceof ServerLevel level) {
            subject.unregisterAuditoryListener(level);
        }
    }

    @SubscribeEvent
    public void onServerChat(ServerChatEvent event) {
        ServerPlayer player = event.getPlayer();
        PACSpeechNetwork.receivePlayerChat(player, event.getRawText());
    }

    @SubscribeEvent
    public void onPlayerCraftedItem(PlayerEvent.ItemCraftedEvent event) {
        if (!(event.getEntity() instanceof ServerPlayer player)
                || !(player.level() instanceof ServerLevel level)
                || !player.isAlive()
                || !(event.getInventory() instanceof CraftingContainer craftingGrid)) {
            return;
        }

        ItemStack craftedOutput = event.getCrafting();
        if (craftedOutput.isEmpty()) return;

        // The three-argument overload returns only the recipe value. Use the
        // ID-aware overload so the observed recipe can be remembered by stable ID.
        var recipeMatch = level.getRecipeManager().getRecipeFor(
                RecipeType.CRAFTING, craftingGrid, level, null
        );
        if (recipeMatch.isEmpty()) return;

        var matchedRecipe = recipeMatch.get();
        var recipe = matchedRecipe.getSecond();
        if (!recipe.canCraftInDimensions(2, 2)) return;
        var recipeId = matchedRecipe.getFirst();

        for (PACSubjectEntity subject : level.getEntitiesOfClass(
                PACSubjectEntity.class,
                player.getBoundingBox().inflate(CRAFT_DEMONSTRATION_RANGE)
        )) {
            boolean canSeeCraft = PACPerspective.canPerceiveEntity(
                    subject, player, CRAFT_DEMONSTRATION_RANGE
            );
            if (!shouldLearnCraftingRecipe(
                    subject.isAlive(),
                    canSeeCraft,
                    recipe.canCraftInDimensions(2, 2),
                    !craftedOutput.isEmpty(),
                    subject.hasLearnedCraftingRecipe(recipeId)
            )) {
                continue;
            }
            subject.rememberCraftingRecipe(recipeId, craftedOutput.copy());
        }
    }

    static boolean shouldLearnCraftingRecipe(
            boolean subjectAlive,
            boolean subjectCanSeeCraft,
            boolean recipeFitsTwoByTwo,
            boolean hasCraftedOutput,
            boolean alreadyLearned
    ) {
        return subjectAlive
                && subjectCanSeeCraft
                && recipeFitsTwoByTwo
                && hasCraftedOutput
                && !alreadyLearned;
    }
}
