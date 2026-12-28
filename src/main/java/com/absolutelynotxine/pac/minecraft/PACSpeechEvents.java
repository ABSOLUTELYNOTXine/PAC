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

/** Routes local player communication and records directly observed crafting demonstrations. */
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

    /**
     * Learn from a successful vanilla crafting event while the real input grid
     * is still available. Knowledge is recorded separately for each subject
     * that is alive and can currently see the player craft the item.
     */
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

        var recipeHolder = level.getRecipeManager().getRecipeFor(
                RecipeType.CRAFTING, craftingGrid, level
        );
        if (recipeHolder.isEmpty()) return;

        var recipe = recipeHolder.get();
        if (!recipe.canCraftInDimensions(2, 2)) return;
        var recipeId = recipe.getId();

        for (PACSubjectEntity subject : level.getEntitiesOfClass(
                PACSubjectEntity.class,
                player.getBoundingBox().inflate(CRAFT_DEMONSTRATION_RANGE)
        )) {
            if (!PACCraftingDemonstrationPolicy.shouldLearn(
                    subject.isAlive(),
                    PACPerspective.canPerceiveEntity(subject, player, CRAFT_DEMONSTRATION_RANGE),
                    recipe.canCraftInDimensions(2, 2),
                    !craftedOutput.isEmpty(),
                    subject.hasLearnedCraftingRecipe(recipeId)
            )) {
                continue;
            }
            subject.rememberCraftingRecipe(recipeId, craftedOutput.copy());
        }
    }
}
