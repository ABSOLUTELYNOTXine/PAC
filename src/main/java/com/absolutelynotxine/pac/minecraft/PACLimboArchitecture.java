package com.absolutelynotxine.pac.minecraft;

import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraftforge.event.level.ChunkEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;

/**
 * Deterministic organic Limbo formation. The open surface stays white concrete;
 * irregular earth-like strands rise from it as curved, branching cave forms.
 * Existing chunks containing the former quartz/glass ceilings are migrated once.
 */
public final class PACLimboArchitecture {
    private static final int MIN_BLOCK = -64;
    private static final int MAX_BLOCK = 63;
    private static final int MAX_BUILD_HEIGHT = 16;

    @SubscribeEvent
    public void onChunkLoad(ChunkEvent.Load event) {
        if (!(event.getLevel() instanceof ServerLevel level)
                || !level.dimension().equals(PACDimensions.LIMBO)) {
            return;
        }

        ChunkAccess chunk = event.getChunk();
        ChunkPos chunkPos = chunk.getPos();
        int minX = chunkPos.getMinBlockX();
        int minZ = chunkPos.getMinBlockZ();
        if (minX > MAX_BLOCK || minX + 15 < MIN_BLOCK
                || minZ > MAX_BLOCK || minZ + 15 < MIN_BLOCK) {
            return;
        }

        boolean migration = !event.isNewChunk() && containsLegacyCeiling(chunk, minX, minZ);
        if (!event.isNewChunk() && !migration) {
            return;
        }

        BlockPos.MutableBlockPos mutable = new BlockPos.MutableBlockPos();
        for (int localX = 0; localX < 16; localX++) {
            int x = minX + localX;
            if (x < MIN_BLOCK || x > MAX_BLOCK) continue;
            for (int localZ = 0; localZ < 16; localZ++) {
                int z = minZ + localZ;
                if (z < MIN_BLOCK || z > MAX_BLOCK) continue;
                for (int y = 1; y <= MAX_BUILD_HEIGHT; y++) {
                    mutable.set(x, y, z);
                    if (migration && isLegacyArchitectureBlock(chunk.getBlockState(mutable))) {
                        chunk.setBlockState(mutable, Blocks.AIR.defaultBlockState(), false);
                    }
                    BlockState state = blockAt(x, y, z);
                    if (state != null) {
                        chunk.setBlockState(mutable, state, false);
                    }
                }
            }
        }
        chunk.setUnsaved(true);
    }

    private static boolean containsLegacyCeiling(ChunkAccess chunk, int minX, int minZ) {
        BlockPos.MutableBlockPos mutable = new BlockPos.MutableBlockPos();
        for (int localX = 0; localX < 16; localX++) {
            int x = minX + localX;
            if (x < MIN_BLOCK || x > MAX_BLOCK) continue;
            for (int localZ = 0; localZ < 16; localZ++) {
                int z = minZ + localZ;
                if (z < MIN_BLOCK || z > MAX_BLOCK) continue;
                for (int y = 8; y <= 13; y++) {
                    mutable.set(x, y, z);
                    BlockState state = chunk.getBlockState(mutable);
                    if (state.is(Blocks.SMOOTH_QUARTZ) || state.is(Blocks.SEA_LANTERN)
                            || state.is(Blocks.LIGHT_GRAY_STAINED_GLASS)) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    private static boolean isLegacyArchitectureBlock(BlockState state) {
        return state.is(Blocks.BARRIER)
                || state.is(Blocks.LIGHT_GRAY_CONCRETE)
                || state.is(Blocks.GRAY_CONCRETE)
                || state.is(Blocks.LIGHT_GRAY_STAINED_GLASS)
                || state.is(Blocks.SMOOTH_QUARTZ)
                || state.is(Blocks.SEA_LANTERN);
    }

    public enum BlockKind {
        UNCHANGED,
        BARRIER,
        WHITE_CONCRETE,
        ROOTED_DIRT,
        DIRT,
        COARSE_DIRT,
        GRAVEL,
        STONE
    }

    /**
     * Pure deterministic layout query. It can be tested without bootstrapping
     * Minecraft's block registry or loading a dimension.
     */
    public static BlockKind blockKindAt(int x, int y, int z) {
        if (x < MIN_BLOCK || x > MAX_BLOCK || z < MIN_BLOCK || z > MAX_BLOCK) {
            return BlockKind.UNCHANGED;
        }
        if (isOuterBarrier(x, z)) return BlockKind.BARRIER;
        if (y == 1) return BlockKind.WHITE_CONCRETE;
        if (y < 2 || y > MAX_BUILD_HEIGHT) return BlockKind.UNCHANGED;

        double score = Math.min(
                Math.min(distanceAlongX(x, y, z), distanceAlongZ(x, y, z)),
                Math.min(distanceBranchAlongX(x, y, z), distanceBranchAlongZ(x, y, z))
        );
        double roughness = 0.09D * Math.sin(x * 0.31D + z * 0.27D + y * 0.43D)
                + 0.055D * Math.sin(x * 0.13D - z * 0.17D + y * 0.19D);
        double surface = 1.0D + roughness;
        if (score > surface) return BlockKind.UNCHANGED;

        int texture = Math.floorMod(x * 31 + y * 17 + z * 13, 29);
        if (score < 0.24D) return texture == 0 ? BlockKind.STONE : BlockKind.ROOTED_DIRT;
        if (score < 0.52D) return texture < 3 ? BlockKind.ROOTED_DIRT : BlockKind.DIRT;
        if (score < 0.80D) return texture < 5 ? BlockKind.STONE : BlockKind.COARSE_DIRT;
        return texture < 9 ? BlockKind.GRAVEL : BlockKind.DIRT;
    }

    /** Maps the pure layout result to actual registered Minecraft block states. */
    public static BlockState blockAt(int x, int y, int z) {
        return switch (blockKindAt(x, y, z)) {
            case UNCHANGED -> null;
            case BARRIER -> Blocks.BARRIER.defaultBlockState();
            case WHITE_CONCRETE -> Blocks.WHITE_CONCRETE.defaultBlockState();
            case ROOTED_DIRT -> Blocks.ROOTED_DIRT.defaultBlockState();
            case DIRT -> Blocks.DIRT.defaultBlockState();
            case COARSE_DIRT -> Blocks.COARSE_DIRT.defaultBlockState();
            case GRAVEL -> Blocks.GRAVEL.defaultBlockState();
            case STONE -> Blocks.STONE.defaultBlockState();
        };
    }

    public static boolean isInsidePlayableBounds(int x, int z) {
        return x >= MIN_BLOCK && x <= MAX_BLOCK && z >= MIN_BLOCK && z <= MAX_BLOCK;
    }

    private static boolean isOuterBarrier(int x, int z) {
        return x == MIN_BLOCK || x == MAX_BLOCK || z == MIN_BLOCK || z == MAX_BLOCK;
    }

    /** A long, rising and falling strand running roughly east-west. */
    private static double distanceAlongX(double x, double y, double z) {
        double progress = (x + 64.0D) / 128.0D;
        double centreZ = 11.0D * Math.sin(x * 0.067D)
                + 3.1D * Math.sin(x * 0.19D + 0.55D);
        double centreY = 2.45D + 5.0D * Math.sin(Math.PI * progress)
                + 0.55D * Math.sin(x * 0.16D);
        double radiusZ = 1.55D + 0.24D * Math.sin(x * 0.11D);
        double radiusY = 1.42D + 0.20D * Math.cos(x * 0.14D);
        return square((z - centreZ) / radiusZ) + square((y - centreY) / radiusY);
    }

    /** A crossing strand with a separate vertical profile and phase. */
    private static double distanceAlongZ(double x, double y, double z) {
        double progress = (z + 64.0D) / 128.0D;
        double centreX = -9.0D + 12.0D * Math.sin(z * 0.061D + 1.15D)
                + 2.4D * Math.sin(z * 0.18D + 0.7D);
        double centreY = 2.55D + 4.25D * Math.sin(Math.PI * progress)
                + 0.48D * Math.cos(z * 0.15D);
        double radiusX = 1.58D + 0.22D * Math.cos(z * 0.13D);
        double radiusY = 1.38D + 0.22D * Math.sin(z * 0.12D);
        return square((x - centreX) / radiusX) + square((y - centreY) / radiusY);
    }

    /** Shorter branch that joins the main structure from its northern side. */
    private static double distanceBranchAlongX(double x, double y, double z) {
        if (x < -43.0D || x > 43.0D) return Double.POSITIVE_INFINITY;
        double progress = (x + 43.0D) / 86.0D;
        double centreZ = -25.0D + 5.0D * Math.sin(x * 0.083D + 0.3D);
        double centreY = 2.25D + 2.8D * Math.sin(Math.PI * progress)
                + 0.28D * Math.sin(x * 0.20D);
        return square((z - centreZ) / 1.42D) + square((y - centreY) / 1.32D);
    }

    /** Shorter branch that joins the main structure from its eastern side. */
    private static double distanceBranchAlongZ(double x, double y, double z) {
        if (z < -41.0D || z > 42.0D) return Double.POSITIVE_INFINITY;
        double progress = (z + 41.0D) / 83.0D;
        double centreX = 27.0D + 4.7D * Math.sin(z * 0.079D + 0.45D);
        double centreY = 2.20D + 3.2D * Math.sin(Math.PI * progress)
                + 0.30D * Math.cos(z * 0.18D);
        return square((x - centreX) / 1.48D) + square((y - centreY) / 1.34D);
    }

    private static double square(double value) {
        return value * value;
    }
}
