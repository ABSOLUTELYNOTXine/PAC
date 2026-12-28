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

/** Routes local player communication and records individually observed crafting demonstrations. */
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
     * A subject learns only from a real crafting action it can currently see.
     * The crafting result event is fired before vanilla consumes the crafting
     * matrix, so the active recipe can be resolved against the actual grid.
     * No subject inventory or crafting GUI is exposed to the player.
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

        var recipe = level.getRecipeManager().getRecipeFor(
                RecipeType.CRAFTING, craftingGrid, level
        );
        if (recipe.isEmpty() || !recipe.get().canCraftInDimensions(2, 2)) return;

        var recipeId = recipe.get().getId();
        for (PACSubjectEntity subject : level.getEntitiesOfClass(
                PACSubjectEntity.class,
                player.getBoundingBox().inflate(CRAFT_DEMONSTRATION_RANGE)
        )) {
            boolean subjectCanSeeCraft = PACPerspective.canPerceiveEntity(
                    subject, player, CRAFT_DEMONSTRATION_RANGE
            );
            if (!PACCraftingDemonstrationPolicy.shouldLearn(
                    subject.isAlive(),
                    subjectCanSeeCraft,
                    recipe.get().canCraftInDimensions(2, 2),
                    !craftedOutput.isEmpty(),
                    subject.hasLearnedCraftingRecipe(recipeId)
            )) {
                continue;
            }

            // Every observing subject records this in its own private memory.
            subject.rememberCraftingRecipe(recipeId, craftedOutput.copy());
        }
    }
}
