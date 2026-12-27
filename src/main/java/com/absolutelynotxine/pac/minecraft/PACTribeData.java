package com.absolutelynotxine.pac.minecraft;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;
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

    @Override
    public synchronized CompoundTag save(CompoundTag tag) {
        ListTag savedMembers = new ListTag();
        for (UUID id : members) {
            CompoundTag member = new CompoundTag();
            member.putUUID("id", id);
            savedMembers.add(member);
        }
        tag.put("members", savedMembers);
        return tag;
    }
}
