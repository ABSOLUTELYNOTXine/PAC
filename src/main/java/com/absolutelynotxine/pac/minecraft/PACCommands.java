package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.PACMod;
import com.mojang.brigadier.context.CommandContext;
import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraftforge.event.RegisterCommandsEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;
import net.minecraftforge.fml.common.Mod;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.network.chat.Component;

/** Test command for creating the first persistent group of five subjects. */
@Mod.EventBusSubscriber(modid = PACMod.MOD_ID)
public final class PACCommands {
    private static final int TRIBE_SIZE = PACTribeData.INITIAL_TRIBE_SIZE;
    private static final int POSITION_ATTEMPTS_PER_SUBJECT = 35;
    private static final double BASE_SPAWN_RADIUS = 4.0D;
    private static final double RING_SPACING = 1.35D;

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

        if (player.isSpectator()) {
            context.getSource().sendFailure(Component.literal(
                    "PAC subjects cannot perceive spectators. Switch to Survival, Adventure or Creative before spawning."
            ));
            return 0;
        }

        ServerLevel level = player.serverLevel();
        PACTribeData tribe = PACTribeData.get(player.getServer());
        int existing = tribe.memberCount();
        if (existing >= TRIBE_SIZE) {
            context.getSource().sendSuccess(
                    () -> Component.literal("The initial five PAC subjects are already registered in this world."),
                    false);
            return TRIBE_SIZE;
        }

        int spawned = 0;
        int factoryFailures = 0;
        int noSafePosition = 0;
        int entityAddFailures = 0;
        int membershipFailures = 0;

        for (int index = existing; index < TRIBE_SIZE; index++) {
            PACSubjectEntity subject = PACEntities.SUBJECT.get().create(level);
            if (subject == null) {
                factoryFailures++;
                continue;
            }

            String displayName = tribe.nextDisplayName();
            if (displayName == null) {
                subject.discard();
                membershipFailures++;
                break;
            }
            subject.setCustomName(Component.literal(displayName));
            subject.setCustomNameVisible(true);

            double baseAngle = (Math.PI * 2.0D * index) / TRIBE_SIZE;
            float yaw = (float) (Math.toDegrees(baseAngle + Math.PI) - 90.0D);
            if (!placeAtSafeSurface(level, player, subject, index, yaw)) {
                subject.discard();
                noSafePosition++;
                continue;
            }

            if (!level.addFreshEntity(subject)) {
                subject.discard();
                entityAddFailures++;
                continue;
            }

            if (!tribe.addMember(subject.getUUID())) {
                subject.discard();
                membershipFailures++;
                break;
            }
            spawned++;
        }

        int finalTotal = tribe.memberCount();
        String details = "spawned=" + spawned
                + ", factory=" + factoryFailures
                + ", no_safe_surface=" + noSafePosition
                + ", add_entity=" + entityAddFailures
                + ", membership=" + membershipFailures;
        context.getSource().sendSuccess(
                () -> Component.literal("PAC tribe: " + finalTotal + "/" + TRIBE_SIZE
                        + " | " + details),
                false
        );
        return spawned;
    }

    /**
     * Searches several rings around the player and uses the terrain heightmap.
     * Each candidate is checked with the actual subject bounding box before it
     * is committed to the world, so uneven ground and nearby blocks are handled.
     */
    private static boolean placeAtSafeSurface(
            ServerLevel level,
            ServerPlayer player,
            PACSubjectEntity subject,
            int tribeIndex,
            float yaw
    ) {
        for (int attempt = 0; attempt < POSITION_ATTEMPTS_PER_SUBJECT; attempt++) {
            int ring = attempt / 5;
            int slot = attempt % 5;
            double radius = BASE_SPAWN_RADIUS + ring * RING_SPACING;
            double angle = (Math.PI * 2.0D * (tribeIndex + slot)) / TRIBE_SIZE
                    + (ring % 2 == 0 ? 0.0D : 0.16D);

            int blockX = net.minecraft.util.Mth.floor(player.getX() + Math.cos(angle) * radius);
            int blockZ = net.minecraft.util.Mth.floor(player.getZ() + Math.sin(angle) * radius);
            BlockPos surface = level.getHeightmapPos(
                    Heightmap.Types.MOTION_BLOCKING_NO_LEAVES,
                    new BlockPos(blockX, player.blockPosition().getY(), blockZ)
            );

            if (surface.getY() <= level.getMinBuildHeight()
                    || surface.getY() + 1 >= level.getMaxBuildHeight()) {
                continue;
            }
            if (!level.getFluidState(surface).isEmpty()
                    || !level.getFluidState(surface.above()).isEmpty()) {
                continue;
            }

            BlockPos support = surface.below();
            if (!level.getBlockState(support).isSolidRender(level, support)) {
                continue;
            }

            float candidateYaw = (float) (Math.toDegrees(Math.atan2(
                    player.getZ() - (blockZ + 0.5D),
                    player.getX() - (blockX + 0.5D)
            )) - 90.0D);
            subject.moveTo(blockX + 0.5D, surface.getY(), blockZ + 0.5D, candidateYaw, 0.0F);
            subject.setYHeadRot(candidateYaw);
            subject.setYBodyRot(candidateYaw);
            if (level.noCollision(subject)) {
                return true;
            }
        }
        return false;
    }
}
