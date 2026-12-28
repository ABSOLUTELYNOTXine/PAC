package com.absolutelynotxine.pac.minecraft;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;
import net.minecraft.core.BlockPos;
import net.minecraft.server.MinecraftServer;
import net.minecraft.world.level.saveddata.SavedData;

import java.util.ArrayList;
import java.util.List;
import java.util.UUID;

/** World-persistent membership ledger for the initial five-subject tribe. */
public final class PACTribeData extends SavedData {
    public static final int INITIAL_TRIBE_SIZE = 5;
    private static final String DATA_KEY = "pac_initial_tribe_v1";
    private static final List<String> DISPLAY_NAMES = List.of(
            "Ash", "Flint", "Moss", "Reed", "Ember"
    );

    private final List<UUID> members = new ArrayList<>();
    private BlockPos bestCampPosition;
    private String bestCampDimension = "";
    private UUID bestCampScout;
    private double bestCampScore = -1.0D;
    private long bestCampSurveyedAt;
    private int bestCampWater;
    private int bestCampWood;
    private int bestCampFood;
    private int bestCampStone;

    public static PACTribeData get(MinecraftServer server) {
        return server.overworld().getDataStorage().computeIfAbsent(
                PACTribeData::load,
                PACTribeData::new,
                DATA_KEY
        );
    }

    public static PACTribeData load(CompoundTag tag) {
        PACTribeData data = new PACTribeData();
        ListTag savedMembers = tag.getList("members", Tag.TAG_COMPOUND);
        for (int index = 0; index < savedMembers.size(); index++) {
            CompoundTag member = savedMembers.getCompound(index);
            if (member.hasUUID("id")) {
                UUID id = member.getUUID("id");
                if (!data.members.contains(id) && data.members.size() < INITIAL_TRIBE_SIZE) {
                    data.members.add(id);
                }
            }
        }
        if (tag.contains("best_camp_position")) {
            data.bestCampPosition = BlockPos.of(tag.getLong("best_camp_position"));
            data.bestCampDimension = tag.getString("best_camp_dimension");
            data.bestCampScore = tag.getDouble("best_camp_score");
            data.bestCampSurveyedAt = tag.getLong("best_camp_surveyed_at");
            data.bestCampWater = Math.max(0, tag.getInt("best_camp_water"));
            data.bestCampWood = Math.max(0, tag.getInt("best_camp_wood"));
            data.bestCampFood = Math.max(0, tag.getInt("best_camp_food"));
            data.bestCampStone = Math.max(0, tag.getInt("best_camp_stone"));
            if (tag.hasUUID("best_camp_scout")) data.bestCampScout = tag.getUUID("best_camp_scout");
        }
        return data;
    }

    public synchronized boolean addMember(UUID memberId) {
        if (memberId == null || members.contains(memberId) || members.size() >= INITIAL_TRIBE_SIZE) {
            return false;
        }
        members.add(memberId);
        setDirty();
        return true;
    }

    /** Stable, distinct display name allocated by the persisted tribe slot. */
    public synchronized String displayName(UUID memberId) {
        int index = members.indexOf(memberId);
        return index >= 0 ? DISPLAY_NAMES.get(index) : null;
    }

    /** Name reserved for the next not-yet-registered initial tribe member. */
    public synchronized String nextDisplayName() {
        return members.size() < DISPLAY_NAMES.size()
                ? DISPLAY_NAMES.get(members.size()) : null;
    }

    public synchronized int memberCount() {
        return members.size();
    }

    /** The first registered member is the stable leader of the initial tribe. */
    public synchronized UUID leaderId() {
        return members.isEmpty() ? null : members.get(0);
    }

    /** Returns the stable formation slot, or -1 for a non-member. */
    public synchronized int memberIndex(UUID memberId) {
        return memberId == null ? -1 : members.indexOf(memberId);
    }

    public synchronized List<UUID> members() {
        return List.copyOf(members);
    }

    /**
     * Accepts only a site score produced from one member's direct visible rays.
     * The stored coordinate is a scout's report, not undiscovered world data.
     */
    public synchronized boolean considerCampSite(
            String dimension, BlockPos position, double score, UUID scout,
            int water, int wood, int food, int stone, long surveyedAt) {
        if (dimension == null || dimension.isBlank() || position == null || scout == null
                || !Double.isFinite(score)) return false;
        double bounded = Math.max(0.0D, Math.min(1.0D, score));
        if (bestCampPosition != null
                && (bestCampDimension.equals(dimension) && position.equals(bestCampPosition)
                || bounded <= bestCampScore + 0.025D)) {
            return false;
        }
        bestCampDimension = dimension;
        bestCampPosition = position.immutable();
        bestCampScout = scout;
        bestCampScore = bounded;
        bestCampSurveyedAt = surveyedAt;
        bestCampWater = Math.max(0, water);
        bestCampWood = Math.max(0, wood);
        bestCampFood = Math.max(0, food);
        bestCampStone = Math.max(0, stone);
        setDirty();
        return true;
    }

    public synchronized BlockPos bestCampPosition() {
        return bestCampPosition == null ? null : bestCampPosition.immutable();
    }

    public synchronized double bestCampScore() {
        return bestCampScore;
    }

    /** Shared plan text contains only a directly surveyed candidate and its observations. */
    public synchronized String planSummary() {
        if (bestCampPosition == null) {
            return "The tribe is scouting for a safe permanent camp. Compare dry ground, visible water, trees, food sources and stone. Unknown resources are still unknown; keep exploring and report useful discoveries.";
        }
        return "The tribe is still scouting for a safe permanent camp. The best directly surveyed site so far scored "
                + String.format(java.util.Locale.ROOT, "%.2f", bestCampScore)
                + ". The scout visibly noticed water=" + bestCampWater
                + ", wood or leaves=" + bestCampWood
                + ", food plants=" + bestCampFood
                + " and stone=" + bestCampStone
                + ". These are observed nearby resources, not proof that unseen resources are absent. "
                + "Keep the group together and compare other sites before settling.";
    }

    @Override
    public synchronized CompoundTag save(CompoundTag tag) {
        ListTag savedMembers = new ListTag();
        for (UUID id : members) {
            CompoundTag member = new CompoundTag();
            member.putUUID("id", id);
            savedMembers.add(member);
        }
        tag.put("members", savedMembers);
        if (bestCampPosition != null) {
            tag.putLong("best_camp_position", bestCampPosition.asLong());
            tag.putString("best_camp_dimension", bestCampDimension);
            tag.putDouble("best_camp_score", bestCampScore);
            tag.putLong("best_camp_surveyed_at", bestCampSurveyedAt);
            if (bestCampScout != null) tag.putUUID("best_camp_scout", bestCampScout);
            tag.putInt("best_camp_water", bestCampWater);
            tag.putInt("best_camp_wood", bestCampWood);
            tag.putInt("best_camp_food", bestCampFood);
            tag.putInt("best_camp_stone", bestCampStone);
        }
        return tag;
    }
}
