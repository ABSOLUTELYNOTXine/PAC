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
 * Infinite Limbo terrain. The world has a 70-block bedrock foundation, one
 * white-concrete surface layer, and thin, globally continuous white-concrete
 * strands. Every chunk derives its geometry from absolute world coordinates,
 * so neighbouring chunks join without seams and there are no border walls.
 */
public final class PACLimboArchitecture {
    public static final int FLOOR_Y = 70;
    public static final int ARRIVAL_CLEAR_RADIUS = 8;
    private static final int STRAND_TOP_Y = 88;
    private static final int LEGACY_CLEAR_TOP_Y = 96;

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

        boolean legacyChunk = !event.isNewChunk() && hasLegacyFloor(chunk, minX, minZ);
        if (!event.isNewChunk() && !legacyChunk) {
            return;
        }

        BlockPos.MutableBlockPos mutable = new BlockPos.MutableBlockPos();
        for (int localX = 0; localX < 16; localX++) {
            int x = minX + localX;
            for (int localZ = 0; localZ < 16; localZ++) {
                int z = minZ + localZ;

                if (legacyChunk) {
                    // Old saved chunks have their foundation at Y=0..1.
                    // New chunks already received these two layers from the flat generator.
                    for (int y = 0; y < FLOOR_Y; y++) {
                        mutable.set(x, y, z);
                        chunk.setBlockState(mutable, Blocks.BEDROCK.defaultBlockState(), false);
                    }
                    mutable.set(x, FLOOR_Y, z);
                    chunk.setBlockState(mutable, Blocks.WHITE_CONCRETE.defaultBlockState(), false);

                    // Remove old low-altitude dirt strands, walls and obsolete decorations.
                    for (int y = FLOOR_Y + 1; y <= LEGACY_CLEAR_TOP_Y; y++) {
                        mutable.set(x, y, z);
                        chunk.setBlockState(mutable, Blocks.AIR.defaultBlockState(), false);
                    }
                }

                for (int y = FLOOR_Y + 1; y <= STRAND_TOP_Y; y++) {
                    BlockState state = blockAt(x, y, z);
                    if (state != null) {
                        mutable.set(x, y, z);
                        chunk.setBlockState(mutable, state, false);
                    }
                }
            }
        }
        chunk.setUnsaved(true);
    }

    private static boolean hasLegacyFloor(ChunkAccess chunk, int minX, int minZ) {
        BlockPos centre = new BlockPos(minX + 8, 1, minZ + 8);
        BlockPos newFloor = new BlockPos(minX + 8, FLOOR_Y, minZ + 8);
        return chunk.getBlockState(centre).is(Blocks.WHITE_CONCRETE)
                && !chunk.getBlockState(newFloor).is(Blocks.WHITE_CONCRETE);
    }

    public enum BlockKind {
        UNCHANGED,
        BEDROCK,
        WHITE_CONCRETE
    }

    /**
     * Pure, deterministic layout function for tests and chunk decoration.
     * There is intentionally no finite X/Z playable region.
     */
    public static BlockKind blockKindAt(int x, int y, int z) {
        if (y < 0 || y > STRAND_TOP_Y) return BlockKind.UNCHANGED;
        if (y < FLOOR_Y) return BlockKind.BEDROCK;
        if (y == FLOOR_Y) return BlockKind.WHITE_CONCRETE;
        if (isArrivalPad(x, z)) return BlockKind.UNCHANGED;
        return isWhiteConcreteStrand(x, y, z)
                ? BlockKind.WHITE_CONCRETE : BlockKind.UNCHANGED;
    }

    public static BlockState blockAt(int x, int y, int z) {
        return switch (blockKindAt(x, y, z)) {
            case UNCHANGED -> null;
            case BEDROCK -> Blocks.BEDROCK.defaultBlockState();
            case WHITE_CONCRETE -> Blocks.WHITE_CONCRETE.defaultBlockState();
        };
    }

    /** The central arrival pad stays clear above the continuous concrete floor. */
    public static boolean isArrivalPad(int x, int z) {
        return x * x + z * z <= ARRIVAL_CLEAR_RADIUS * ARRIVAL_CLEAR_RADIUS;
    }

    private static boolean isWhiteConcreteStrand(int x, int y, int z) {
        return waveAlongX(x, y, z, -23.0D, 0.4D)
                || waveAlongX(x, y, z, 21.0D, 2.2D)
                || waveAlongZ(x, y, z, -26.0D, 1.4D)
                || waveAlongZ(x, y, z, 25.0D, 3.0D)
                || diagonalWave(x, y, z);
    }

    /** East-west strand. One block thick, with two different spatial frequencies. */
    private static boolean waveAlongX(int x, int y, int z, double offset, double phase) {
        double centreZ = offset
                + 8.0D * Math.sin(x * 0.043D + phase)
                + 2.4D * Math.sin(x * 0.137D + phase * 1.7D);
        double centreY = 73.0D
                + 2.8D * Math.sin(x * 0.061D + phase * 0.7D)
                + 1.1D * Math.sin(x * 0.173D + phase);
        centreY = Math.max(FLOOR_Y + 1.0D, centreY);
        return Math.abs(z - centreZ) <= 0.58D
                && Math.abs(y - centreY) <= 0.72D;
    }

    /** North-south strand with independent curvature and height changes. */
    private static boolean waveAlongZ(int x, int y, int z, double offset, double phase) {
        double centreX = offset
                + 7.4D * Math.sin(z * 0.047D + phase)
                + 2.1D * Math.sin(z * 0.149D + phase * 1.6D);
        double centreY = 73.5D
                + 2.5D * Math.sin(z * 0.057D + phase * 0.8D)
                + 1.0D * Math.cos(z * 0.181D + phase);
        centreY = Math.max(FLOOR_Y + 1.0D, centreY);
        return Math.abs(x - centreX) <= 0.58D
                && Math.abs(y - centreY) <= 0.72D;
    }

    /** A thinner diagonal connector gives the continuous strands occasional crossings. */
    private static boolean diagonalWave(int x, int y, int z) {
        double along = (x + z) * 0.70710678118D;
        double across = (x - z) * 0.70710678118D;
        double centreAcross = 4.0D
                + 5.5D * Math.sin(along * 0.035D + 1.1D)
                + 1.8D * Math.sin(along * 0.119D + 0.4D);
        double centreY = Math.max(FLOOR_Y + 1.0D,
                74.0D + 2.2D * Math.sin(along * 0.052D + 2.0D)
                        + 0.9D * Math.sin(along * 0.163D + 0.7D));
        return Math.abs(across - centreAcross) <= 0.58D
                && Math.abs(y - centreY) <= 0.72D;
    }
}
