package com.absolutelynotxine.pac.minecraft;

import net.minecraft.core.BlockPos;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraftforge.event.level.ChunkEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;

/**
 * Infinite Limbo with open, ground-rooted non-Euclidean-looking forms.
 * Geometry is derived from absolute chunk coordinates: adjacent chunks join
 * deterministically, with no rooms, suspended spaghetti field or finite edge.
 */
public final class PACLimboArchitecture {
    public static final int FLOOR_Y = 70;
    public static final int ARRIVAL_CLEAR_RADIUS = 8;
    public static final int FORM_MIN_Y = FLOOR_Y + 1;
    public static final int FORM_TOP_Y = 114;
    /** Compatibility alias retained for older tests and integrations. */
    public static final int STRAND_MIN_Y = FORM_MIN_Y;
    /** Compatibility alias retained for older tests and integrations. */
    public static final int STRAND_TOP_Y = FORM_TOP_Y;

    private static final int LEGACY_CLEAR_TOP_Y = 140;
    private static final int GRID_SIZE = 32;
    private static final int MAX_FORM_RADIUS = 13;
    private static final long HASH_X = 0x632BE59BD9B4E019L;
    private static final long HASH_Z = 0x9E3779B97F4A7C15L;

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
        if (hasArchitectureMarker(chunk, minX, minZ)) return;

        BlockPos.MutableBlockPos mutable = new BlockPos.MutableBlockPos();
        for (int localX = 0; localX < 16; localX++) {
            int x = minX + localX;
            for (int localZ = 0; localZ < 16; localZ++) {
                int z = minZ + localZ;

                // Rebuild old generated chunks once. The hidden marker below
                // the foundation prevents repeated chunk-load reconstruction.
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

                if (!isArrivalPad(x, z)) {
                    writeLiminalColumn(chunk, mutable, x, z);
                }
            }
        }

        // One invisible, unbreakable marker block at the bottom of the chunk.
        // It is outside the walkable area and identifies the new architecture.
        chunk.setBlockState(new BlockPos(minX, 0, minZ),
                Blocks.BARRIER.defaultBlockState(), false);
        chunk.setUnsaved(true);
    }

    private static boolean hasArchitectureMarker(ChunkAccess chunk, int minX, int minZ) {
        return chunk.getBlockState(new BlockPos(minX, 0, minZ)).is(Blocks.BARRIER);
    }

    private static void writeLiminalColumn(
            ChunkAccess chunk,
            BlockPos.MutableBlockPos mutable,
            int x,
            int z
    ) {
        for (int y = FORM_MIN_Y; y <= FORM_TOP_Y; y++) {
            int material = materialIndexAt(x, y, z);
            if (material < 0) continue;
            mutable.set(x, y, z);
            chunk.setBlockState(mutable, formState(material), false);
        }
    }

    public enum BlockKind {
        UNCHANGED,
        BEDROCK,
        WHITE_CONCRETE,
        LIMINAL_FORM
    }

    /** Pure deterministic occupancy query used by tests and world previews. */
    public static BlockKind blockKindAt(int x, int y, int z) {
        if (y < 0 || y > FORM_TOP_Y) return BlockKind.UNCHANGED;
        if (y < FLOOR_Y) return BlockKind.BEDROCK;
        if (y == FLOOR_Y) return BlockKind.WHITE_CONCRETE;
        if (isArrivalPad(x, z)) return BlockKind.UNCHANGED;
        return materialIndexAt(x, y, z) >= 0
                ? BlockKind.LIMINAL_FORM : BlockKind.UNCHANGED;
    }

    public static BlockState blockAt(int x, int y, int z) {
        if (y < 0 || y > FORM_TOP_Y) return null;
        if (y < FLOOR_Y) return Blocks.BEDROCK.defaultBlockState();
        if (y == FLOOR_Y) return Blocks.WHITE_CONCRETE.defaultBlockState();
        if (isArrivalPad(x, z)) return null;
        int material = materialIndexAt(x, y, z);
        return material < 0 ? null : formState(material);
    }

    /** Central arrival pad remains clear above the continuous floor. */
    public static boolean isArrivalPad(int x, int z) {
        return x * x + z * z <= ARRIVAL_CLEAR_RADIUS * ARRIVAL_CLEAR_RADIUS;
    }

    /**
     * Material index: 0 white concrete, 1 calcite, 2 smooth quartz,
     * 3 quartz, 4 light-gray concrete, 5 white glass, 6 pale-blue glass,
     * 7 sea lantern accent; -1 is empty.
     */
    public static int materialIndexAt(int x, int y, int z) {
        if (y < FORM_MIN_Y || y > FORM_TOP_Y || isArrivalPad(x, z)) return -1;

        int cellX = Math.floorDiv(x, GRID_SIZE);
        int cellZ = Math.floorDiv(z, GRID_SIZE);
        for (int offsetX = -1; offsetX <= 1; offsetX++) {
            for (int offsetZ = -1; offsetZ <= 1; offsetZ++) {
                Form form = formForCell(cellX + offsetX, cellZ + offsetZ);
                if (form == null || !form.contains(x, y, z)) continue;
                return form.materialAt(x, y, z);
            }
        }
        return -1;
    }

    private static Form formForCell(int cellX, int cellZ) {
        long seed = mix(((long) cellX * HASH_X) ^ ((long) cellZ * HASH_Z));
        double xOffset = unit(mix(seed + 11L)) * GRID_SIZE;
        double zOffset = unit(mix(seed + 29L)) * GRID_SIZE;
        double height = 16.0D + unit(mix(seed + 41L)) * 28.0D;
        double radius = 4.0D + unit(mix(seed + 53L)) * 8.0D;
        double angle = unit(mix(seed + 67L)) * Math.PI * 2.0D;
        double phase = unit(mix(seed + 79L)) * Math.PI * 2.0D;
        int type = (int) Math.floor(unit(mix(seed + 97L)) * 4.0D);
        return new Form(
                cellX * GRID_SIZE + xOffset,
                cellZ * GRID_SIZE + zOffset,
                height, radius, angle, phase, type, seed
        );
    }

    private static BlockState formState(int material) {
        return switch (material) {
            case 0 -> Blocks.WHITE_CONCRETE.defaultBlockState();
            case 1 -> Blocks.CALCITE.defaultBlockState();
            case 2 -> Blocks.SMOOTH_QUARTZ.defaultBlockState();
            case 3 -> Blocks.QUARTZ_BLOCK.defaultBlockState();
            case 4 -> Blocks.LIGHT_GRAY_CONCRETE.defaultBlockState();
            case 5 -> Blocks.WHITE_STAINED_GLASS.defaultBlockState();
            case 6 -> Blocks.LIGHT_BLUE_STAINED_GLASS.defaultBlockState();
            case 7 -> Blocks.SEA_LANTERN.defaultBlockState();
            default -> throw new IllegalArgumentException("Unknown Limbo material " + material);
        };
    }

    private record Form(
            double anchorX,
            double anchorZ,
            double height,
            double radius,
            double angle,
            double phase,
            int type,
            long seed
    ) {
        boolean contains(int x, int y, int z) {
            double up = y - FLOOR_Y;
            if (up < 0.0D || up > height) return false;
            double dx = x + 0.5D - anchorX;
            double dz = z + 0.5D - anchorZ;
            double cosine = Math.cos(angle);
            double sine = Math.sin(angle);
            double along = dx * cosine + dz * sine;
            double across = -dx * sine + dz * cosine;
            double t = up / height;

            return switch (type) {
                case 0 -> containsTwistedSpire(dx, dz, up, t);
                case 1 -> containsBrokenArch(along, across, up);
                case 2 -> containsFoldedPlane(along, across, up, t);
                case 3 -> containsSplitRib(dx, dz, up, t);
                default -> false;
            };
        }

        private boolean containsTwistedSpire(double dx, double dz, double up, double t) {
            double twist = phase + t * Math.PI * 2.6D;
            double centreX = Math.sin(twist) * radius * 0.16D;
            double centreZ = Math.cos(twist) * radius * 0.16D;
            double core = 0.85D + 0.55D * (1.0D - t);
            double coreX = dx - centreX;
            double coreZ = dz - centreZ;
            if (coreX * coreX + coreZ * coreZ <= core * core) return true;

            if (t < 0.52D) return false;
            double branchProgress = (t - 0.52D) / 0.48D;
            for (int side : new int[]{-1, 1}) {
                double branchX = centreX + side * branchProgress * radius * 0.56D;
                double branchZ = centreZ + branchProgress * radius * 0.22D;
                double bx = dx - branchX;
                double bz = dz - branchZ;
                double width = 0.75D - branchProgress * 0.25D;
                if (bx * bx + bz * bz <= width * width) return true;
            }
            return false;
        }

        private boolean containsBrokenArch(double along, double across, double up) {
            double verticalCentre = height * 0.48D;
            double verticalRadius = height * 0.50D;
            double horizontalRadius = radius;
            double ellipse = (along * along) / (horizontalRadius * horizontalRadius)
                    + ((up - verticalCentre) * (up - verticalCentre))
                    / (verticalRadius * verticalRadius);
            double planeThickness = 0.12D + 0.025D * Math.sin(phase + up * 0.19D);
            boolean ring = Math.abs(ellipse - 1.0D) <= planeThickness;
            return ring && Math.abs(across) <= 0.9D;
        }

        private boolean containsFoldedPlane(double along, double across, double up, double t) {
            double fold = Math.sin(phase + t * Math.PI * 1.8D) * radius * 0.24D;
            double lean = (t - 0.5D) * radius * 0.24D;
            return Math.abs(across - fold - lean) <= 0.78D
                    && Math.abs(along) <= radius * (0.82D + 0.18D * Math.sin(t * Math.PI));
        }

        private boolean containsSplitRib(double dx, double dz, double up, double t) {
            double curve = Math.sin(phase + t * Math.PI * 1.45D) * radius * 0.20D;
            double spine = dx - curve;
            double spineRadius = 0.9D + 0.2D * Math.sin(t * Math.PI);
            if (spine * spine + dz * dz <= spineRadius * spineRadius) return true;

            if (t < 0.42D) return false;
            double progress = (t - 0.42D) / 0.58D;
            double branchOffset = progress * radius * 0.72D;
            for (int side : new int[]{-1, 1}) {
                double bx = dx - curve - side * branchOffset;
                double bz = dz - side * branchOffset * 0.35D;
                if (bx * bx + bz * bz <= 0.72D * 0.72D) return true;
            }
            return false;
        }

        int materialAt(int x, int y, int z) {
            long value = mix(seed
                    ^ ((long) x * 73_428_767L)
                    ^ ((long) y * 912_931L)
                    ^ ((long) z * 43_828_927L));
            if (Math.floorMod(value, 31L) == 0L) return 7;
            int palette = (int) Math.floorMod(value >>> 8, 7L);
            // Keep the forms mostly pale, with sparse colder translucent seams.
            if (type == 1 && Math.floorMod(value >>> 16, 5L) == 0L) return 6;
            if (type == 2 && Math.floorMod(value >>> 20, 7L) == 0L) return 5;
            return palette;
        }
    }

    private static long mix(long value) {
        value ^= value >>> 30;
        value *= 0xBF58476D1CE4E5B9L;
        value ^= value >>> 27;
        value *= 0x94D049BB133111EBL;
        return value ^ (value >>> 31);
    }

    private static double unit(long value) {
        return (value >>> 11) * 0x1.0p-53;
    }
}
