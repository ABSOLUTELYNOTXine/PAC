package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.core.Experience;
import com.absolutelynotxine.pac.core.PACMind;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.Tag;
import net.minecraft.network.chat.Component;
import net.minecraft.network.protocol.Packet;
import net.minecraft.network.protocol.game.ClientGamePacketListener;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.ai.attributes.AttributeSupplier;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.PathfinderMob;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.Vec3;
import net.minecraft.world.phys.AABB;
import net.minecraftforge.network.NetworkHooks;

import java.util.HashMap;
import java.util.Map;
import java.util.UUID;

/**
 * First in-game PAC subject: persistent identity, private autobiographical
 * state, local speech reception and strictly filtered visual contact.
 *
 * This is an integration demonstrator, not yet a learned autonomous policy.
 */
public final class PACSubjectEntity extends PathfinderMob {
    private static final double PERCEPTION_RANGE = 32.0D;
    private static final long MEMORY_REPEAT_TICKS = 100L;
    private static final int MAX_TRACKED_CONTACTS = 128;

    private PACMind mind;
    private final Map<UUID, Long> lastPerceivedAt = new HashMap<>();

    public PACSubjectEntity(EntityType<? extends PathfinderMob> entityType, Level level) {
        super(entityType, level);
        this.mind = new PACMind(getUUID());
        getPersistentData().putBoolean("pac_subject", true);
        setPersistenceRequired();
    }

    public static AttributeSupplier.Builder createAttributes() {
        return Mob.createMobAttributes()
                .add(Attributes.MAX_HEALTH, 20.0D)
                .add(Attributes.MOVEMENT_SPEED, 0.10D)
                .add(Attributes.FOLLOW_RANGE, PERCEPTION_RANGE);
    }

    /** No hard-coded goal tree is installed in the first perception demo. */
    @Override
    protected void registerGoals() {
    }

    @Override
    public Vec3 getViewVector(float partialTicks) {
        // PAC vision follows the head/camera direction, not the mob's body yaw.
        return Vec3.directionFromRotation(getXRot(), getYHeadRot());
    }

    @Override
    protected void defineSynchedData() {
        super.defineSynchedData();
    }

    @Override
    public void tick() {
        super.tick();
        if (level().isClientSide || !(level() instanceof ServerLevel serverLevel) || !isAlive()) {
            return;
        }

        mind.advance(0.05D);
        PACSpeechNetwork.drainInbox(this, mind);

        if (tickCount % 10 == 0) {
            updateVisualPerception(serverLevel);
        }
    }

    private void updateVisualPerception(ServerLevel serverLevel) {
        long now = serverLevel.getGameTime();
        AABB searchArea = getBoundingBox().inflate(PERCEPTION_RANGE);
        for (ServerPlayer player : serverLevel.getEntitiesOfClass(
                ServerPlayer.class, searchArea,
                candidate -> candidate.isAlive() && !candidate.isSpectator())) {
            if (!PACPerspective.canPerceiveEntity(this, player, PERCEPTION_RANGE)) {
                continue;
            }

            Long previous = lastPerceivedAt.get(player.getUUID());
            if (previous == null || now - previous >= MEMORY_REPEAT_TICKS) {
                boolean newContact = previous == null;
                mind.experience(new Experience(
                        now,
                        Experience.Kind.SOCIAL_OBSERVATION,
                        "visual_contact_with_player",
                        player.getUUID(),
                        Map.of(
                                "familiarity", newContact ? 0.30D : 0.18D,
                                "novelty", newContact ? 0.80D : 0.10D,
                                "personal_relevance", 0.55D
                        )
                ));
                rememberContactTime(player.getUUID(), now);
            }

            getLookControl().setLookAt(player, 20.0F, 20.0F);
        }
    }

    private void rememberContactTime(UUID playerId, long gameTime) {
        if (!lastPerceivedAt.containsKey(playerId)
                && lastPerceivedAt.size() >= MAX_TRACKED_CONTACTS) {
            UUID oldest = lastPerceivedAt.entrySet().stream()
                    .min(Map.Entry.comparingByValue())
                    .map(Map.Entry::getKey)
                    .orElse(null);
            if (oldest != null) {
                lastPerceivedAt.remove(oldest);
            }
        }
        lastPerceivedAt.put(playerId, gameTime);
    }

    @Override
    public InteractionResult mobInteract(Player player, InteractionHand hand) {
        if (level().isClientSide) {
            return InteractionResult.SUCCESS;
        }
        if (player instanceof ServerPlayer serverPlayer) {
            PACMind.MindSnapshot state = mind.snapshot();
            serverPlayer.displayClientMessage(Component.literal(
                    "PAC | memories: " + state.autobiographicalEpisodeCount()
                            + " | known contacts: " + state.knownRelationships()
                            + " | living contacts: " + state.livingKnownRelationships()
                            + " | uncertainty: " + String.format(java.util.Locale.ROOT, "%.2f",
                            state.affect().uncertainty())
            ), false);
        }
        return InteractionResult.CONSUME;
    }

    @Override
    public void addAdditionalSaveData(CompoundTag tag) {
        super.addAdditionalSaveData(tag);
        tag.put("pac_mind", mind.save());

        CompoundTag contactTimes = new CompoundTag();
        lastPerceivedAt.forEach((id, time) -> contactTimes.putLong(id.toString(), time));
        tag.put("pac_last_perceived_at", contactTimes);
    }

    @Override
    public void readAdditionalSaveData(CompoundTag tag) {
        super.readAdditionalSaveData(tag);
        if (tag.contains("pac_mind", Tag.TAG_COMPOUND)) {
            mind = PACMind.load(tag.getCompound("pac_mind"));
        } else {
            mind = new PACMind(getUUID());
        }

        lastPerceivedAt.clear();
        CompoundTag contactTimes = tag.getCompound("pac_last_perceived_at");
        for (String key : contactTimes.getAllKeys()) {
            try {
                lastPerceivedAt.put(UUID.fromString(key), contactTimes.getLong(key));
            } catch (IllegalArgumentException ignored) {
                // Ignore malformed legacy contact keys without discarding the mind.
            }
        }
        getPersistentData().putBoolean("pac_subject", true);
    }

    @Override
    public Packet<ClientGamePacketListener> getAddEntityPacket() {
        return NetworkHooks.getEntitySpawningPacket(this);
    }

    public PACMind mind() {
        return mind;
    }
}
