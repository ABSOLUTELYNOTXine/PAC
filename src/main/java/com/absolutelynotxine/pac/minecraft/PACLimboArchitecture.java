package com.absolutelynotxine.pac.minecraft;

import net.minecraft.core.BlockPos;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraftforge.event.level.ChunkEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;

/**
 * Infinite Limbo: an uninterrupted white floor beneath a dense, braided field
 * of suspended strands. Geometry is derived from absolute coordinates, so
 * adjacent chunks join without seams and no finite border is introduced.
 */
public final class PACLimboArchitecture {
    public static final int FLOOR_Y = 70;
    public static final int ARRIVAL_CLEAR_RADIUS = 8;
    public static final int STRAND_MIN_Y = 80;
    public static final int STRAND_TOP_Y = 132;
    private static final int LEGACY_CLEAR_TOP_Y = 140;
    private static final int STRAND_COUNT = 42;
    private static final double GOLDEN_ANGLE = 2.399963229728653D;

    @SubscribeEvent
    public void onChunkLoad(ChunkEvent.Load event) {
        if (!(event.getLevel() instanceof net.minecraft.server.level.ServerLevel level)
                || !level.dimension().equals(PACDimensions.LIMBO)) {
            return;
        }

        ChunkAccess chunk = event.getChunk();
        ChunkPos chunkPos = chunk.getPos();
        int minX = chunkPos.getMinBlockX();
        int minZ = chunkPos.getMinBlockZ();
        boolean legacyChunk = !event.isNewChunk() && hasLegacyFloor(chunk, minX, minZ);
        if (!event.isNewChunk() && !legacyChunk) return;

        BlockPos.MutableBlockPos mutable = new BlockPos.MutableBlockPos();
        for (int localX = 0; localX < 16; localX++) {
            int x = minX + localX;
            for (int localZ = 0; localZ < 16; localZ++) {
                int z = minZ + localZ;
                if (legacyChunk) {
                    // Migrate old low-floor chunks and remove all obsolete strands.
                    for (int y = 0; y < FLOOR_Y; y++) {
                        mutable.set(x, y, z);
                        chunk.setBlockState(mutable, Blocks.BEDROCK.defaultBlockState(), false);
                    }
                    mutable.set(x, FLOOR_Y, z);
                    chunk.setBlockState(mutable, Blocks.WHITE_CONCRETE.defaultBlockState(), false);
                    for (int y = FLOOR_Y + 1; y <= LEGACY_CLEAR_TOP_Y; y++) {
                        mutable.set(x, y, z);
                        chunk.setBlockState(mutable, Blocks.AIR.defaultBlockState(), false);
                    }
                }
                if (!isArrivalPad(x, z)) {
                    writeSpaghettiColumn(chunk, mutable, x, z);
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

    private static void writeSpaghettiColumn(
            ChunkAccess chunk,
            BlockPos.MutableBlockPos mutable,
            int x,
            int z
    ) {
        for (int strand = 0; strand < STRAND_COUNT; strand++) {
            StrandPath path = pathAt(strand, x, z);
            double acrossDistance = path.acrossCoordinate() - path.acrossCenter();
            if (Math.abs(acrossDistance) > path.halfWidth()) continue;

            int fromY = Math.max(STRAND_MIN_Y,
                    (int) Math.floor(path.centerY() - path.halfHeight()) - 1);
            int toY = Math.min(STRAND_TOP_Y,
                    (int) Math.ceil(path.centerY() + path.halfHeight()) + 1);
            double normalizedAcross = acrossDistance / path.halfWidth();
            for (int y = fromY; y <= toY; y++) {
                double normalizedHeight = (y - path.centerY()) / path.halfHeight();
                if (normalizedAcross * normalizedAcross
                        + normalizedHeight * normalizedHeight > 1.0D) {
                    continue;
                }
                mutable.set(x, y, z);
                chunk.setBlockState(mutable, strandState(strand, x, y, z), false);
            }
        }
    }

    public enum BlockKind {
        UNCHANGED,
        BEDROCK,
        WHITE_CONCRETE
    }

    /** Pure occupancy query for tests; material selection is handled by blockAt. */
    public static BlockKind blockKindAt(int x, int y, int z) {
        if (y < 0 || y > STRAND_TOP_Y) return BlockKind.UNCHANGED;
        if (y < FLOOR_Y) return BlockKind.BEDROCK;
        if (y == FLOOR_Y) return BlockKind.WHITE_CONCRETE;
        if (y < STRAND_MIN_Y || isArrivalPad(x, z)) return BlockKind.UNCHANGED;
        return findSpaghettiStrand(x, y, z) >= 0
                ? BlockKind.WHITE_CONCRETE : BlockKind.UNCHANGED;
    }

    public static BlockState blockAt(int x, int y, int z) {
        if (y < 0 || y > STRAND_TOP_Y) return null;
        if (y < FLOOR_Y) return Blocks.BEDROCK.defaultBlockState();
        if (y == FLOOR_Y) return Blocks.WHITE_CONCRETE.defaultBlockState();
        if (y < STRAND_MIN_Y || isArrivalPad(x, z)) return null;
        int strand = findSpaghettiStrand(x, y, z);
        return strand < 0 ? null : strandState(strand, x, y, z);
    }

    /** Central arrival pad remains clear above the continuous floor. */
    public static boolean isArrivalPad(int x, int z) {
        return x * x + z * z <= ARRIVAL_CLEAR_RADIUS * ARRIVAL_CLEAR_RADIUS;
    }

    private static int findSpaghettiStrand(int x, int y, int z) {
        for (int strand = 0; strand < STRAND_COUNT; strand++) {
            StrandPath path = pathAt(strand, x, z);
            double dx = (path.acrossCoordinate() - path.acrossCenter()) / path.halfWidth();
            double dy = (y - path.centerY()) / path.halfHeight();
            if (dx * dx + dy * dy <= 1.0D) return strand;
        }
        return -1;
    }

    private static StrandPath pathAt(int strand, int x, int z) {
        double angle = strand * GOLDEN_ANGLE;
        double cosine = Math.cos(angle);
        double sine = Math.sin(angle);
        double along = x * cosine + z * sine;
        double across = -x * sine + z * cosine;
        double phase = strand * 1.731D;
        double lane = ((strand % 9) - 4) * 3.25D;

        double acrossCenter = lane
                + 6.2D * Math.sin(along * 0.025D + phase)
                + 2.3D * Math.sin(along * 0.077D + phase * 0.27D);
        double centerY = 93.0D
                + (strand % 7) * 4.4D
                + 5.2D * Math.sin(along * 0.031D + phase * 0.63D)
                + 1.6D * Math.sin(along * 0.101D + phase * 0.19D);
        double halfWidth = strand % 6 == 0 ? 1.25D : 0.85D;
        double halfHeight = strand % 5 == 0 ? 1.35D : 0.90D;
        return new StrandPath(across, acrossCenter, centerY, halfWidth, halfHeight);
    }

    /** Pure material index for tests and deterministic palette evaluation: 0..6 palette, 7 sea lantern, -1 empty. */
    public static int materialIndexAt(int x, int y, int z) {
        if (y < STRAND_MIN_Y || y > STRAND_TOP_Y || isArrivalPad(x, z)) return -1;
        int strand = findSpaghettiStrand(x, y, z);
        return strand < 0 ? -1 : strandMaterialIndex(strand, x, y, z);
    }

    private static int strandMaterialIndex(int strand, int x, int y, int z) {
        long hash = (long) x * 73_428_767L
                + (long) y * 912_931L
                + (long) z * 43_828_927L
                + strand * 6_364_136_223_846_793L;
        return Math.floorMod(hash, 37L) == 0L ? 7 : strand % 7;
    }

    private static BlockState strandState(int strand, int x, int y, int z) {
        return switch (strandMaterialIndex(strand, x, y, z)) {
            case 0, 1 -> Blocks.WHITE_CONCRETE.defaultBlockState();
            case 2 -> Blocks.CALCITE.defaultBlockState();
            case 3 -> Blocks.SMOOTH_QUARTZ.defaultBlockState();
            case 4 -> Blocks.QUARTZ_BLOCK.defaultBlockState();
            case 5 -> Blocks.WHITE_STAINED_GLASS.defaultBlockState();
            case 6 -> Blocks.LIGHT_BLUE_STAINED_GLASS.defaultBlockState();
            case 7 -> Blocks.SEA_LANTERN.defaultBlockState();
            default -> throw new IllegalStateException("Invalid Limbo strand material index");
        };
    }

    private record StrandPath(
            double acrossCoordinate,
            double acrossCenter,
            double centerY,
            double halfWidth,
            double halfHeight
    ) {
    }
}
