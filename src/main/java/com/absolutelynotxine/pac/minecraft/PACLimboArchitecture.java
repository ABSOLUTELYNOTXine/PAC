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
 * Deterministic compact Limbo architecture.
 * It decorates newly generated chunks only. Existing chunks are never
 * regenerated on reload, preserving later changes to the world.
 */
public final class PACLimboArchitecture {
    private static final int MIN_BLOCK = -64;
    private static final int MAX_BLOCK = 63;
    private static final int MAX_BUILD_HEIGHT = 13;

    @SubscribeEvent
    public void onChunkLoad(ChunkEvent.Load event) {
        if (!event.isNewChunk() || !(event.getLevel() instanceof ServerLevel level)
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

        BlockPos.MutableBlockPos mutable = new BlockPos.MutableBlockPos();
        for (int localX = 0; localX < 16; localX++) {
            int x = minX + localX;
            if (x < MIN_BLOCK || x > MAX_BLOCK) continue;
            for (int localZ = 0; localZ < 16; localZ++) {
                int z = minZ + localZ;
                if (z < MIN_BLOCK || z > MAX_BLOCK) continue;
                for (int y = 1; y <= MAX_BUILD_HEIGHT; y++) {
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

    public enum BlockKind {
        UNCHANGED,
        BARRIER,
        WHITE_CONCRETE,
        LIGHT_GRAY_CONCRETE,
        GRAY_CONCRETE,
        LIGHT_GRAY_STAINED_GLASS,
        SMOOTH_QUARTZ,
        SEA_LANTERN
    }

    /**
     * Pure deterministic layout query. This method does not touch Minecraft's
     * global block registry and can be tested without bootstrapping a game.
     */
    public static BlockKind blockKindAt(int x, int y, int z) {
        if (x < MIN_BLOCK || x > MAX_BLOCK || z < MIN_BLOCK || z > MAX_BLOCK) {
            return BlockKind.UNCHANGED;
        }

        if (y == 1) {
            BlockKind accent = floorAccentKind(x, z);
            return accent == null ? BlockKind.UNCHANGED : accent;
        }
        if (y < 2 || y > MAX_BUILD_HEIGHT) {
            return BlockKind.UNCHANGED;
        }

        if (isOuterBarrier(x, z)) return BlockKind.BARRIER;
        if (isOuterVisibleWall(x, z)) return wallMaterialKind(y);

        int ceilingY = ceilingHeightAt(x, z);
        if (ceilingY < 0) return BlockKind.UNCHANGED;
        if (isRoomWall(x, z)) return wallMaterialKind(y);
        if (y == ceilingY) {
            return isLightPosition(x, z) ? BlockKind.SEA_LANTERN : BlockKind.SMOOTH_QUARTZ;
        }
        return BlockKind.UNCHANGED;
    }

    /** Maps the pure layout result to actual registered Minecraft block states. */
    public static BlockState blockAt(int x, int y, int z) {
        return switch (blockKindAt(x, y, z)) {
            case UNCHANGED -> null;
            case BARRIER -> Blocks.BARRIER.defaultBlockState();
            case WHITE_CONCRETE -> Blocks.WHITE_CONCRETE.defaultBlockState();
            case LIGHT_GRAY_CONCRETE -> Blocks.LIGHT_GRAY_CONCRETE.defaultBlockState();
            case GRAY_CONCRETE -> Blocks.GRAY_CONCRETE.defaultBlockState();
            case LIGHT_GRAY_STAINED_GLASS -> Blocks.LIGHT_GRAY_STAINED_GLASS.defaultBlockState();
            case SMOOTH_QUARTZ -> Blocks.SMOOTH_QUARTZ.defaultBlockState();
            case SEA_LANTERN -> Blocks.SEA_LANTERN.defaultBlockState();
        };
    }

    public static boolean isInsidePlayableBounds(int x, int z) {
        return x >= MIN_BLOCK && x <= MAX_BLOCK && z >= MIN_BLOCK && z <= MAX_BLOCK;
    }

    private static BlockKind floorAccentKind(int x, int z) {
        boolean mainCorridor = Math.abs(x) <= 2 || Math.abs(z) <= 2;
        if (mainCorridor && Math.floorMod(x + z, 9) == 0) {
            return BlockKind.LIGHT_GRAY_CONCRETE;
        }
        if (isCentralHall(x, z) && Math.floorMod(x - z, 13) == 0) {
            return BlockKind.GRAY_CONCRETE;
        }
        return null;
    }

    private static boolean isOuterBarrier(int x, int z) {
        return x == MIN_BLOCK || x == MAX_BLOCK || z == MIN_BLOCK || z == MAX_BLOCK;
    }

    private static boolean isOuterVisibleWall(int x, int z) {
        return x == MIN_BLOCK + 1 || x == MAX_BLOCK - 1
                || z == MIN_BLOCK + 1 || z == MAX_BLOCK - 1;
    }

    private static int ceilingHeightAt(int x, int z) {
        if (isCentralHall(x, z)) return 13;
        if (isNorthRoom(x, z) || isEastRoom(x, z)
                || isSouthRoom(x, z) || isWestRoom(x, z)) return 9;
        if (isMainCorridor(x, z) || isLoopCorridor(x, z)) return 8;
        return -1;
    }

    private static boolean isCentralHall(int x, int z) {
        return Math.abs(x) <= 13 && Math.abs(z) <= 13;
    }

    private static boolean isNorthRoom(int x, int z) {
        return x >= -12 && x <= 12 && z >= -42 && z <= -20;
    }

    private static boolean isEastRoom(int x, int z) {
        return x >= 20 && x <= 42 && z >= -12 && z <= 12;
    }

    private static boolean isSouthRoom(int x, int z) {
        return x >= -12 && x <= 12 && z >= 20 && z <= 42;
    }

    private static boolean isWestRoom(int x, int z) {
        return x >= -42 && x <= -20 && z >= -12 && z <= 12;
    }

    private static boolean isMainCorridor(int x, int z) {
        return Math.abs(x) <= 2 || Math.abs(z) <= 2;
    }

    private static boolean isLoopCorridor(int x, int z) {
        boolean verticalLeg = Math.abs(Math.abs(x) - 49) <= 1 && Math.abs(z) <= 49;
        boolean horizontalLeg = Math.abs(Math.abs(z) - 49) <= 1 && Math.abs(x) <= 49;
        boolean northConnector = x >= 4 && x <= 6 && z >= -49 && z <= -42;
        boolean eastConnector = z >= 4 && z <= 6 && x >= 42 && x <= 49;
        boolean southConnector = x >= -6 && x <= -4 && z >= 42 && z <= 49;
        boolean westConnector = z >= -6 && z <= -4 && x >= -49 && x <= -42;
        return verticalLeg || horizontalLeg || northConnector
                || eastConnector || southConnector || westConnector;
    }

    private static boolean isRoomWall(int x, int z) {
        if (isCentralHall(x, z)) {
            return (Math.abs(z) == 13 && Math.abs(x) > 2)
                    || (Math.abs(x) == 13 && Math.abs(z) > 2);
        }
        if (isNorthRoom(x, z)) return northRoomWall(x, z);
        if (isEastRoom(x, z)) return eastRoomWall(x, z);
        if (isSouthRoom(x, z)) return southRoomWall(x, z);
        if (isWestRoom(x, z)) return westRoomWall(x, z);
        return false;
    }

    private static boolean northRoomWall(int x, int z) {
        if (x == -12 || x == 12) return true;
        if (z == -20) return Math.abs(x) > 2;
        return z == -42 && !(x >= 4 && x <= 6);
    }

    private static boolean eastRoomWall(int x, int z) {
        if (z == -12 || z == 12) return true;
        if (x == 20) return Math.abs(z) > 2;
        return x == 42 && !(z >= 4 && z <= 6);
    }

    private static boolean southRoomWall(int x, int z) {
        if (x == -12 || x == 12) return true;
        if (z == 20) return Math.abs(x) > 2;
        return z == 42 && !(x >= -6 && x <= -4);
    }

    private static boolean westRoomWall(int x, int z) {
        if (z == -12 || z == 12) return true;
        if (x == -20) return Math.abs(z) > 2;
        return x == -42 && !(z >= -6 && z <= -4);
    }

    private static BlockKind wallMaterialKind(int y) {
        if (y == 6) return BlockKind.LIGHT_GRAY_STAINED_GLASS;
        if (y <= 4) return BlockKind.WHITE_CONCRETE;
        return BlockKind.LIGHT_GRAY_CONCRETE;
    }

    private static boolean isLightPosition(int x, int z) {
        return Math.floorMod(x + 2 * z, 19) == 0;
    }
}
