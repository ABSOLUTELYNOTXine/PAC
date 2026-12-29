package com.absolutelynotxine.pac.minecraft;

import net.minecraft.core.Direction;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;
import net.minecraft.util.Mth;

import java.util.Locale;

/**
 * Server-side, perspective-limited adapter from a live PAC body to PAC Lab
 * sensory schema v2 (128 floats).
 *
 * Only the subject's own body/storage and blocks intersected by its fifteen
 * visual rays are exposed. No entity enumeration, remote block lookup,
 * container peeking or spectator state enters this packet.
 *
 * The coordinate features are local to the subject's first observation in
 * each dimension and saturate at +/-12 blocks. PAC Lab uses bounded-map
 * coordinates, while Minecraft is unbounded, so this is an explicit domain
 * transform rather than a claim that the two coordinate systems are identical.
 */
public final class PACMinecraftObservationAdapter {
    public static final int OBSERVATION_SIZE = 128;
    public static final int ACTION_SIZE = 12;
    public static final int SCHEMA_VERSION = 2;

    public static final float VISION_RANGE = 10.0F;
    public static final float BLOCK_REACH = 4.5F;
    public static final float LOCAL_POSITION_RANGE = 12.0F;

    private static final float[] HORIZONTAL_OFFSETS = {-40.0F, -20.0F, 0.0F, 20.0F, 40.0F};
    private static final float[] VERTICAL_OFFSETS = {-10.0F, 0.0F, 10.0F};

    private PACMinecraftObservationAdapter() {
    }

    /**
     * Captures one schema-v2 observation from the subject's currently available
     * first-person senses. Must be called on the Minecraft server thread.
     */
    public static float[] capture(PACSubjectEntity subject, ServerLevel level) {
        if (subject == null || level == null || subject.level() != level
                || level.isClientSide || !level.getServer().isSameThread()) {
            throw new IllegalArgumentException("PAC observations must be captured for a subject on its server thread");
        }

        float[] observation = new float[OBSERVATION_SIZE];
        writeBodyAndInventory(subject, level, observation);
        writeVisualRays(subject, level, observation);
        writeReticleAndFeedback(subject, level, observation);
        observation[127] = 1.0F;
        return observation;
    }

    /**
     * Returns the motor command that was executed to produce the latest body
     * state. Call beside capture() on the same server-thread observation point.
     */
    public static float[] captureAction(PACSubjectEntity subject) {
        if (subject == null || subject.level().isClientSide
                || !(subject.level() instanceof ServerLevel level)
                || !level.getServer().isSameThread()) {
            throw new IllegalArgumentException("PAC motor action must be captured on its subject's server thread");
        }
        return subject.brainActionSnapshot();
    }

    private static void writeBodyAndInventory(
            PACSubjectEntity subject,
            ServerLevel level,
            float[] observation
    ) {
        double[] origin = ensureDimensionOrigin(subject, level);
        observation[0] = normalizeLocalPosition(subject.getX(), origin[0]);
        observation[1] = normalizeLocalPosition(subject.getY(), origin[1]);
        observation[2] = normalizeLocalPosition(subject.getZ(), origin[2]);

        Vec3 velocity = subject.getDeltaMovement();
        observation[3] = clamp((float) (velocity.x / 0.5D), -1.0F, 1.0F);
        observation[4] = clamp((float) (velocity.y / 0.5D), -1.0F, 1.0F);
        observation[5] = clamp((float) (velocity.z / 0.5D), -1.0F, 1.0F);

        double yaw = Math.toRadians(subject.getYHeadRot());
        // Minecraft positive pitch looks down; PAC Lab positive pitch looks up.
        double pitch = -Math.toRadians(subject.getXRot());
        observation[6] = (float) Math.sin(yaw);
        observation[7] = (float) Math.cos(yaw);
        observation[8] = (float) Math.sin(pitch);
        observation[9] = (float) Math.cos(pitch);
        observation[10] = subject.onGround() ? 1.0F : 0.0F;

        float maxHealth = subject.getMaxHealth();
        observation[11] = maxHealth > 0.0F
                ? clamp(subject.getHealth() / maxHealth, 0.0F, 1.0F) : 0.0F;

        // PAC Lab training episodes are 64 ticks and start at full hunger.
        // PathfinderMob has no player food/saturation system, so schema v2's
        // hunger feature is held at its training-default value, not fabricated.
        observation[12] = 1.0F;

        for (int material = 0; material < 3; material++) {
            observation[13 + material] =
                    clamp(subject.inventoryMaterialCount(material) / 64.0F, 0.0F, 1.0F);
        }
        // Schema-v2 learned a three-choice hotbar code. The live body now has
        // all nine slots; map the selected index continuously across [-1, 1].
        observation[16] = clamp((subject.selectedHotbarSlot() / 8.0F) * 2.0F - 1.0F, -1.0F, 1.0F);
    }

    private static void writeVisualRays(
            PACSubjectEntity subject,
            ServerLevel level,
            float[] observation
    ) {
        Vec3 eye = subject.getEyePosition();
        int rayIndex = 0;

        for (float verticalOffset : VERTICAL_OFFSETS) {
            float rayPitch = subject.getXRot() - verticalOffset;
            for (float horizontalOffset : HORIZONTAL_OFFSETS) {
                float rayYaw = subject.getYHeadRot() + horizontalOffset;
                Vec3 direction = Vec3.directionFromRotation(rayPitch, rayYaw).normalize();
                Vec3 end = eye.add(direction.scale(VISION_RANGE));
                BlockHitResult hit = level.clip(new ClipContext(
                        eye,
                        end,
                        ClipContext.Block.COLLIDER,
                        ClipContext.Fluid.NONE,
                        subject
                ));

                int offset = 17 + rayIndex * 6;
                if (hit.getType() != HitResult.Type.BLOCK) {
                    observation[offset] = 1.0F;
                    observation[offset + 5] = 1.0F;
                } else {
                    BlockState state = level.getBlockState(hit.getBlockPos());
                    int material = materialIndex(state);
                    observation[offset + material] = 1.0F;
                    observation[offset + 5] = clamp(
                            (float) (Math.sqrt(eye.distanceToSqr(hit.getLocation())) / VISION_RANGE),
                            0.0F, 1.0F
                    );
                }
                rayIndex++;
            }
        }
    }

    private static void writeReticleAndFeedback(
            PACSubjectEntity subject,
            ServerLevel level,
            float[] observation
    ) {
        Vec3 eye = subject.getEyePosition();
        Vec3 centreDirection = Vec3.directionFromRotation(
                subject.getXRot(), subject.getYHeadRot()).normalize();
        BlockHitResult centreHit = level.clip(new ClipContext(
                eye,
                eye.add(centreDirection.scale(BLOCK_REACH)),
                ClipContext.Block.OUTLINE,
                ClipContext.Fluid.NONE,
                subject
        ));

        if (centreHit.getType() == HitResult.Type.BLOCK) {
            BlockState state = level.getBlockState(centreHit.getBlockPos());
            double distance = Math.sqrt(eye.distanceToSqr(centreHit.getLocation()));
            observation[107] = 1.0F;
            observation[108] = clamp((float) (distance / BLOCK_REACH), 0.0F, 1.0F);
            int face = faceIndex(centreHit.getDirection());
            observation[109 + face] = 1.0F;
            observation[115] = isWoodOrSand(state) ? 1.0F : 0.0F;
            observation[116] = isOre(state) ? 1.0F : 0.0F;
        }

        // The Minecraft action adapter does not yet implement mining,
        // placing or item-use actions. Those event channels remain zero until
        // actual body actions exist, rather than reporting imaginary successes.
        observation[117] = 0.0F;
        observation[118] = 0.0F;
        observation[119] = (subject.horizontalCollision || subject.verticalCollision)
                ? 1.0F : 0.0F;
        observation[120] = 0.0F;
        observation[121] = 0.0F;
        observation[122] = 0.0F;
        observation[123] = (float) (level.getGameTime() % 20L) / 19.0F;
        observation[124] = subject.onGround() ? 1.0F : 0.0F;
        observation[125] = subject.getDeltaMovement().lengthSqr() > 0.0001D
                ? 1.0F : 0.0F;
        observation[126] = clamp(subject.inventoryItemCount() / 64.0F, 0.0F, 1.0F);
    }

    private static double[] ensureDimensionOrigin(PACSubjectEntity subject, ServerLevel level) {
        CompoundTag data = subject.getPersistentData();
        String dimension = level.dimension().location().toString()
                .toLowerCase(Locale.ROOT).replace(':', '_').replace('/', '_');
        String prefix = "pac_brain_origin_" + dimension;
        String setKey = prefix + "_set";
        if (!data.getBoolean(setKey)) {
            data.putDouble(prefix + "_x", subject.getX());
            data.putDouble(prefix + "_y", subject.getY());
            data.putDouble(prefix + "_z", subject.getZ());
            data.putBoolean(setKey, true);
        }
        return new double[]{
                data.getDouble(prefix + "_x"),
                data.getDouble(prefix + "_y"),
                data.getDouble(prefix + "_z")
        };
    }

    public static float normalizeLocalPosition(double position, double origin) {
        return clamp((float) ((position - origin) / LOCAL_POSITION_RANGE), -1.0F, 1.0F);
    }

    /** PAC Lab material classes: air=0, stone=1, wood=2, sand=3, ore=4. */
    public static int materialIndex(BlockState state) {
        if (state == null || state.isAir()) return 0;
        if (isOre(state)) return 4;
        if (state.is(net.minecraft.tags.BlockTags.LOGS)
                || state.is(net.minecraft.tags.BlockTags.PLANKS)) return 2;
        if (state.is(net.minecraft.tags.BlockTags.SAND)
                || state.is(Blocks.SAND) || state.is(Blocks.RED_SAND)) return 3;
        return 1;
    }

    public static boolean isOre(BlockState state) {
        if (state == null) return false;
        return state.is(net.minecraft.tags.BlockTags.COAL_ORES)
                || state.is(net.minecraft.tags.BlockTags.COPPER_ORES)
                || state.is(net.minecraft.tags.BlockTags.DIAMOND_ORES)
                || state.is(net.minecraft.tags.BlockTags.EMERALD_ORES)
                || state.is(net.minecraft.tags.BlockTags.GOLD_ORES)
                || state.is(net.minecraft.tags.BlockTags.IRON_ORES)
                || state.is(net.minecraft.tags.BlockTags.LAPIS_ORES)
                || state.is(net.minecraft.tags.BlockTags.REDSTONE_ORES);
    }

    private static boolean isWoodOrSand(BlockState state) {
        return state.is(net.minecraft.tags.BlockTags.LOGS)
                || state.is(net.minecraft.tags.BlockTags.PLANKS)
                || state.is(net.minecraft.tags.BlockTags.SAND)
                || state.is(Blocks.SAND)
                || state.is(Blocks.RED_SAND);
    }

    public static int faceIndex(Direction direction) {
        return switch (direction) {
            case WEST -> 0;
            case EAST -> 1;
            case DOWN -> 2;
            case UP -> 3;
            case NORTH -> 4;
            case SOUTH -> 5;
        };
    }

    public static float clamp(float value, float min, float max) {
        return Mth.clamp(value, min, max);
    }
}
