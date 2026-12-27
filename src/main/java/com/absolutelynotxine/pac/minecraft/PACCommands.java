package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.PACMod;
import com.mojang.brigadier.Command;
import com.mojang.brigadier.context.CommandContext;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.phys.Vec3;
import net.minecraftforge.event.RegisterCommandsEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;
import net.minecraftforge.fml.common.Mod;

/** Test command for creating the first persistent group of five subjects. */
@Mod.EventBusSubscriber(modid = PACMod.MOD_ID)
public final class PACCommands {
    private static final int TRIBE_SIZE = PACTribeData.INITIAL_TRIBE_SIZE;
    private static final double SPAWN_RADIUS = 4.0D;

    private PACCommands() {
    }

    @SubscribeEvent
    public static void register(RegisterCommandsEvent event) {
        event.getDispatcher().register(Commands.literal("pac")
                .then(Commands.literal("spawn").executes(PACCommands::spawnTribe)));
    }

    private static int spawnTribe(CommandContext<CommandSourceStack> context) {
        ServerPlayer player;
        try {
            player = context.getSource().getPlayerOrException();
        } catch (Exception exception) {
            context.getSource().sendFailure(Component.literal("Run /pac spawn as a player."));
            return 0;
        }

        ServerLevel level = player.serverLevel();
        PACTribeData tribe = PACTribeData.get(player.getServer());
        int existing = tribe.memberCount();
        if (existing >= TRIBE_SIZE) {
            context.getSource().sendSuccess(
                    () -> Component.literal("The initial five PAC subjects are already registered in this world."), false);
            return TRIBE_SIZE;
        }

        int spawned = 0;
        for (int index = existing; index < TRIBE_SIZE; index++) {
            double angle = (Math.PI * 2.0D * index) / TRIBE_SIZE;
            double x = player.getX() + Math.cos(angle) * SPAWN_RADIUS;
            double z = player.getZ() + Math.sin(angle) * SPAWN_RADIUS;
            PACSubjectEntity subject = PACEntities.SUBJECT.get().create(level);
            if (subject == null) {
                continue;
            }

            float yaw = (float) (Math.toDegrees(Math.atan2(player.getZ() - z, player.getX() - x)) - 90.0D);
            subject.moveTo(x, player.getY(), z, yaw, 0.0F);
            subject.setYHeadRot(yaw);
            subject.setYBodyRot(yaw);
            if (!level.noCollision(subject) || !level.addFreshEntity(subject)) {
                subject.discard();
                break;
            }
            if (!tribe.addMember(subject.getUUID())) {
                subject.discard();
                break;
            }
            spawned++;
        }

        int finalTotal = tribe.memberCount();
        context.getSource().sendSuccess(
                () -> Component.literal("PAC tribe: " + finalTotal + "/" + TRIBE_SIZE
                        + " persistent members registered for this world. Subjects record only players inside their 80-degree view and line of sight."),
                false
        );
        return spawned;
    }
}
