package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.PACMod;
import com.mojang.brigadier.context.CommandContext;
import com.mojang.brigadier.arguments.StringArgumentType;
import com.mojang.brigadier.exceptions.CommandSyntaxException;
import net.minecraft.commands.arguments.EntityArgument;
import net.minecraft.core.BlockPos;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraftforge.event.RegisterCommandsEvent;
import net.minecraftforge.event.server.ServerStoppingEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;
import net.minecraftforge.fml.common.Mod;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.network.chat.Component;

import java.util.Locale;
import java.util.UUID;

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
                .then(Commands.literal("spawn").executes(PACCommands::spawnTribe))
                .then(Commands.literal("brain")
                        .then(Commands.literal("status").executes(PACCommands::brainStatus))
                        .then(Commands.literal("load").executes(PACCommands::brainLoad))
                        .then(Commands.literal("test").executes(PACCommands::brainTest))
                        .then(Commands.literal("probe")
                                .then(Commands.argument("subject", EntityArgument.entity())
                                        .executes(PACCommands::brainProbe)))
                        .then(Commands.literal("unload").executes(PACCommands::brainUnload)))
                .then(Commands.literal("language")
                        .then(Commands.literal("status").executes(PACCommands::languageStatus))
                        .then(Commands.literal("load").executes(PACCommands::languageLoad))
                        .then(Commands.literal("reload").executes(PACCommands::languageReload))
                        .then(Commands.literal("test").executes(PACCommands::languageTest))
                        .then(Commands.literal("set")
                                .then(Commands.argument("language", StringArgumentType.word())
                                        .executes(PACCommands::languageSet))))
                .then(Commands.literal("craft")
                        .then(Commands.argument("subject", EntityArgument.entity())
                                .then(Commands.argument("recipe", StringArgumentType.word())
                                        .executes(PACCommands::craftLearnedRecipe)))));
    }

    private static int languageStatus(CommandContext<CommandSourceStack> context) {
        context.getSource().sendSuccess(
                () -> Component.literal(PACLanguageRuntime.statusLine()),
                false
        );
        return 1;
    }

    private static int languageLoad(CommandContext<CommandSourceStack> context) {
        CommandSourceStack source = context.getSource();
        MinecraftServer server = source.getServer();
        source.sendSuccess(() -> Component.literal(
                "Loading embedded SmolLM2-135M-Instruct INT4 from the PAC model bundle."),
                false);
        PACLanguageRuntime.loadModel().whenComplete((message, failure) ->
                server.execute(() -> {
                    if (failure != null) {
                        source.sendFailure(Component.literal(
                                "PAC compact language model load failed: " + rootMessage(failure)));
                    } else {
                        source.sendSuccess(() -> Component.literal(message), false);
                    }
                }));
        return 1;
    }

    private static int languageReload(CommandContext<CommandSourceStack> context) {
        String status = PACLanguageRuntime.reloadSettings();
        context.getSource().sendSuccess(() -> Component.literal(status), false);
        return 1;
    }

    private static int languageTest(CommandContext<CommandSourceStack> context) {
        CommandSourceStack source = context.getSource();
        MinecraftServer server = source.getServer();
        source.sendSuccess(() -> Component.literal(
                "PAC compact language generation test queued."), false);
        PACLanguageRuntime.testConnection().whenComplete((reply, failure) -> server.execute(() -> {
            if (failure != null) {
                source.sendFailure(Component.literal(
                        "PAC compact language test failed: " + rootMessage(failure)));
            } else {
                source.sendSuccess(() -> Component.literal(
                        "PAC compact language model replied: " + reply), false);
            }
        }));
        return 1;
    }

    private static int languageSet(CommandContext<CommandSourceStack> context) {
        String requested = StringArgumentType.getString(context, "language");
        try {
            String status = PACLanguageRuntime.setLanguage(requested);
            context.getSource().sendSuccess(() -> Component.literal(status), false);
            return 1;
        } catch (IllegalArgumentException | IllegalStateException exception) {
            context.getSource().sendFailure(Component.literal(exception.getMessage()));
            return 0;
        }
    }

    private static int craftLearnedRecipe(CommandContext<CommandSourceStack> context)
            throws CommandSyntaxException {
        CommandSourceStack source = context.getSource();
        Entity selected = EntityArgument.getEntity(context, "subject");
        if (!(selected instanceof PACSubjectEntity subject)
                || !(subject.level() instanceof ServerLevel level)
                || level.getServer() != source.getServer()) {
            source.sendFailure(Component.literal("The selected entity must be a PAC subject in this server."));
            return 0;
        }

        if (source.getEntity() instanceof ServerPlayer invokingPlayer
                && (invokingPlayer.level() != level
                || invokingPlayer.distanceToSqr(subject) > 64.0D)) {
            source.sendFailure(Component.literal("Move within eight blocks of the PAC subject before using its workbench."));
            return 0;
        }

        String rawId = StringArgumentType.getString(context, "recipe");
        ResourceLocation recipeId = ResourceLocation.tryParse(rawId);
        if (recipeId == null) {
            source.sendFailure(Component.literal("Invalid recipe identifier: " + rawId));
            return 0;
        }

        PACCraftingService.CraftResult result =
                PACCraftingService.craftLearnedRecipe(subject, recipeId);
        if (!result.crafted()) {
            source.sendFailure(Component.literal(
                    subject.getDisplayName().getString() + ": " + result.message()));
            return 0;
        }

        source.sendSuccess(() -> Component.literal(
                subject.getDisplayName().getString() + " " + result.message()), false);
        return 1;
    }

    private static int brainStatus(CommandContext<CommandSourceStack> context) {
        context.getSource().sendSuccess(
                () -> Component.literal(PACBrainOnnxRuntime.getInstance().statusLine()),
                false
        );
        return 1;
    }

    private static int brainLoad(CommandContext<CommandSourceStack> context) {
        CommandSourceStack source = context.getSource();
        MinecraftServer server = source.getServer();
        source.sendSuccess(
                () -> Component.literal("PACBrain model loading queued: "
                        + PACBrainOnnxRuntime.defaultModelPath()),
                false
        );

        PACBrainOnnxRuntime.getInstance().loadConfiguredModelAsync()
                .whenComplete((message, failure) -> server.execute(() -> {
                    if (failure != null) {
                        source.sendFailure(Component.literal(
                                "PACBrain model load failed: " + rootMessage(failure)));
                    } else {
                        source.sendSuccess(() -> Component.literal(message), false);
                    }
                }));
        return 1;
    }

    private static int brainTest(CommandContext<CommandSourceStack> context) {
        CommandSourceStack source = context.getSource();
        MinecraftServer server = source.getServer();
        PACBrainOnnxRuntime runtime = PACBrainOnnxRuntime.getInstance();
        if (!runtime.isLoaded()) {
            source.sendFailure(Component.literal(
                    "Load a PACBrain model first with /pac brain load."));
            return 0;
        }

        UUID diagnosticId = UUID.randomUUID();
        PACBrainStateData temporaryState = new PACBrainStateData();
        source.sendSuccess(
                () -> Component.literal("PACBrain diagnostic inference queued. No subject state will be changed."),
                false
        );

        runtime.runStepAsync(
                diagnosticId,
                new float[PACBrainOnnxRuntime.OBSERVATION_SIZE],
                new float[PACBrainOnnxRuntime.ACTION_SIZE],
                temporaryState.snapshot()
        ).whenComplete((result, failure) -> {
            if (result != null) result.discard();
            server.execute(() -> {
                if (failure != null) {
                    source.sendFailure(Component.literal(
                            "PACBrain diagnostic inference failed: " + rootMessage(failure)));
                } else {
                    source.sendSuccess(() -> Component.literal(
                            "PACBrain diagnostic inference passed. Outputs and recurrent state were validated; no subject was modified."),
                            false);
                }
            });
        });
        return 1;
    }

    private static int brainProbe(CommandContext<CommandSourceStack> context)
            throws CommandSyntaxException {
        CommandSourceStack source = context.getSource();
        MinecraftServer server = source.getServer();
        PACBrainOnnxRuntime runtime = PACBrainOnnxRuntime.getInstance();
        if (!runtime.isLoaded()) {
            source.sendFailure(Component.literal(
                    "Load a PACBrain model first with /pac brain load."));
            return 0;
        }

        Entity selected = EntityArgument.getEntity(context, "subject");
        if (!(selected instanceof PACSubjectEntity subject)
                || !(subject.level() instanceof ServerLevel level)
                || level.getServer() != server) {
            source.sendFailure(Component.literal(
                    "The selected entity must be a PAC subject in this server."));
            return 0;
        }
        if (runtime.isSubjectInFlight(subject.getUUID())) {
            source.sendFailure(Component.literal(
                    "This subject already has a PACBrain step in flight."));
            return 0;
        }

        final float[] observation;
        final float[] action;
        try {
            observation = PACMinecraftObservationAdapter.capture(subject, level);
            action = PACMinecraftObservationAdapter.captureAction(subject);
        } catch (RuntimeException exception) {
            source.sendFailure(Component.literal(
                    "Could not capture the subject's current sensory packet: " + rootMessage(exception)));
            return 0;
        }

        source.sendSuccess(
                () -> Component.literal("Live PACBrain step queued for "
                        + subject.getDisplayName().getString() + ". Java movement remains in control."),
                false
        );

        runtime.runStepAsync(
                subject.getUUID(), observation, action, subject.brainState().snapshot()
        ).whenComplete((result, failure) -> server.execute(() -> {
            if (failure != null) {
                source.sendFailure(Component.literal(
                        "Live PACBrain step failed: " + rootMessage(failure)));
                return;
            }
            if (result == null) {
                source.sendFailure(Component.literal("Live PACBrain step returned no result."));
                return;
            }

            try {
                float[] salienceValues = result.attentionSalience();
                float[] workspace = result.workspaceWeights();
                float salience = salienceValues.length == 0 ? 0.0F : salienceValues[0];
                String workspaceText = workspace.length == 4
                        ? String.format(Locale.ROOT, "[%.2f, %.2f, %.2f, %.2f]",
                                workspace[0], workspace[1], workspace[2], workspace[3])
                        : "unavailable";
                result.commitTo(subject);
                source.sendSuccess(
                        () -> Component.literal("Live PACBrain step committed to "
                                + subject.getDisplayName().getString()
                                + " | salience=" + String.format(Locale.ROOT, "%.3f", salience)
                                + " | workspace[self, vision, reticle, feedback]=" + workspaceText
                                + " | no action control was applied."),
                        false
                );
            } catch (RuntimeException exception) {
                result.discard();
                source.sendFailure(Component.literal(
                        "The PACBrain result became stale and was discarded: " + rootMessage(exception)));
            }
        }));
        return 1;
    }

    private static int brainUnload(CommandContext<CommandSourceStack> context) {
        CommandSourceStack source = context.getSource();
        MinecraftServer server = source.getServer();
        source.sendSuccess(
                () -> Component.literal("PACBrain model unload queued."),
                false
        );
        PACBrainOnnxRuntime.getInstance().unloadAsync()
                .whenComplete((message, failure) -> server.execute(() -> {
                    if (failure != null) {
                        source.sendFailure(Component.literal(
                                "PACBrain unload failed: " + rootMessage(failure)));
                    } else {
                        source.sendSuccess(() -> Component.literal(message), false);
                    }
                }));
        return 1;
    }

    private static String rootMessage(Throwable throwable) {
        Throwable current = throwable;
        while (current.getCause() != null && current.getCause() != current) {
            current = current.getCause();
        }
        String message = current.getMessage();
        return message == null || message.isBlank()
                ? current.getClass().getSimpleName() : message;
    }

    @SubscribeEvent
    public static void onServerStopping(ServerStoppingEvent event) {
        PACBrainOnnxRuntime.getInstance().unloadAsync();
        PACNativeLanguageModel.getInstance().unload();
        PACSmolLanguageModel.getInstance().unload();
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
