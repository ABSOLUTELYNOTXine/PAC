package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.core.Experience;
import com.absolutelynotxine.pac.core.PACMind;
import com.absolutelynotxine.pac.core.PACReasoningCore;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.network.protocol.Packet;
import net.minecraft.network.protocol.game.ClientGamePacketListener;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.PathfinderMob;
import net.minecraft.world.entity.ai.attributes.AttributeSupplier;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.item.ItemStack;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.gameevent.DynamicGameEventListener;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;
import net.minecraft.world.phys.AABB;
import net.minecraftforge.network.NetworkHooks;

import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;

/**
 * Persistent embodied PAC subject. Its first navigation policy is exploratory
 * and its movement outcomes update a private action-conditioned model.
 */
public final class PACSubjectEntity extends PathfinderMob {
    private static final double PERCEPTION_RANGE = 48.0D;
    private static final long MEMORY_REPEAT_TICKS = 100L;
    private static final int MAX_TRACKED_CONTACTS = 128;
    private static final int MAX_TRACKED_VISIBLE_SURFACES = 128;
    private static final long SURFACE_REPEAT_TICKS = 600L;

    private PACMind mind;
    private final PACBrainStateData brainState = new PACBrainStateData();
    private final PACLanguageStateData languageState = new PACLanguageStateData();
    private final PACConversationStateData conversationState = new PACConversationStateData();
    private final PACMinecraftActionAdapter brainAction = new PACMinecraftActionAdapter();
    private final PACInventory inventory;
    private final PACBehaviorController behaviorController = new PACBehaviorController();
    private final PACConflictController conflictController = new PACConflictController();
    private final DynamicGameEventListener<PACAuralPerception.Listener> auditoryEventListener =
            new DynamicGameEventListener<>(new PACAuralPerception.Listener(this));
    private ServerLevel auditoryListenerLevel;
    private int lastObstacleJumpTick = -1000;
    private final Map<UUID, Long> lastPerceivedAt = new HashMap<>();
    private final Map<UUID, Long> lastPeerConversationAt = new HashMap<>();
    private UUID visiblePlayerId;
    private UUID visibleSubjectId;
    private final LinkedHashMap<String, SeenSurface> lastSeenSurfaces = new LinkedHashMap<>();
    private Vec3 pendingAuditoryCue;
    private long pendingAuditoryCueAt = Long.MIN_VALUE;

    public PACSubjectEntity(EntityType<? extends PathfinderMob> entityType, Level level) {
        super(entityType, level);
        this.moveControl = new PACSmoothMoveControl(this);
        this.mind = new PACMind(getUUID());
        this.inventory = new PACInventory(this);
        getPersistentData().putBoolean("pac_subject", true);
        setPersistenceRequired();
    }

    public static AttributeSupplier.Builder createAttributes() {
        return Mob.createMobAttributes()
                .add(Attributes.MAX_HEALTH, 20.0D)
                .add(Attributes.ATTACK_DAMAGE, 2.0D)
                .add(Attributes.MOVEMENT_SPEED, PACMovementPolicy.PLAYER_EQUIVALENT_MOVEMENT_SPEED)
                .add(Attributes.FOLLOW_RANGE, PERCEPTION_RANGE);
    }

    @Override
    protected void registerGoals() {
        // PACBehaviorController owns locomotion, including three-dimensional
        // swimming. No second goal is allowed to fight the motor controller.
    }

    @Override
    protected void defineSynchedData() {
        super.defineSynchedData();
    }

    @Override
    public boolean hurt(DamageSource source, float amount) {
        boolean damaged = super.hurt(source, amount);
        if (damaged && !level().isClientSide
                && source != null && source.getEntity() instanceof LivingEntity attacker
                && attacker != this && attacker.isAlive()) {
            if (!(attacker instanceof ServerPlayer player) || !player.isSpectator()) {
                long now = level() instanceof ServerLevel serverLevel
                        ? serverLevel.getGameTime() : tickCount;
                conflictController.observeAttack(this, attacker, amount, now);
            }
        }
        return damaged;
    }

    /** Accepts an apology only from the individual currently involved in the confrontation. */
    public boolean acceptApology(UUID speakerId) {
        if (level().isClientSide || !(level() instanceof ServerLevel serverLevel)) return false;
        return conflictController.acceptApology(this, speakerId, serverLevel.getGameTime());
    }

    @Override
    public void tick() {
        super.tick();
        if (level().isClientSide || !(level() instanceof ServerLevel serverLevel) || !isAlive()) {
            return;
        }

        // Seal last tick's motor commands and actual look rotation before the
        // controller queues movement for the next simulation step.
        brainAction.beginTick(this);
        moveAuditoryListener(serverLevel);
        mind.advance(0.05D, serverLevel.getGameTime());
        if (tickCount % 20 == 0) inventory.equipAvailableDefensiveGear();
        PACSpeechNetwork.drainInbox(this, mind);

        if (tickCount % 10 == 0) {
            updateVisualPerception(serverLevel);
        }
        if (!conflictController.tick(this, serverLevel)) {
            behaviorController.tick(this, serverLevel);
        }
        PACPeerInteraction.tick(this, serverLevel);
        PACBrainInferenceCoordinator.tick(this, serverLevel);
    }

    private void updateVisualPerception(ServerLevel serverLevel) {
        long now = serverLevel.getGameTime();
        AABB searchArea = getBoundingBox().inflate(PERCEPTION_RANGE);
        ServerPlayer nearestVisible = null;
        double nearestDistance = Double.MAX_VALUE;

        for (ServerPlayer player : serverLevel.getEntitiesOfClass(
                ServerPlayer.class, searchArea,
                candidate -> candidate.isAlive() && !candidate.isSpectator())) {
            if (!PACPerspective.canPerceiveEntity(this, player, PERCEPTION_RANGE)) {
                continue;
            }

            double distance = distanceToSqr(player);
            if (PACSocialContact.isEligibleConversationPlayer(
                    player.level() == serverLevel, player.isAlive(),
                    player.isSpectator(), player.isCreative())
                    && distance < nearestDistance) {
                nearestVisible = player;
                nearestDistance = distance;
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
        }

        visiblePlayerId = nearestVisible == null ? null : nearestVisible.getUUID();

        PACSubjectEntity nearestPeer = null;
        double nearestPeerDistance = Double.MAX_VALUE;
        for (PACSubjectEntity candidate : serverLevel.getEntitiesOfClass(
                PACSubjectEntity.class, searchArea,
                other -> other != this && other.isAlive() && !other.isRemoved())) {
            if (!PACPerspective.canPerceiveEntity(this, candidate, PERCEPTION_RANGE)) continue;
            double distance = distanceToSqr(candidate);
            if (distance < nearestPeerDistance) {
                nearestPeer = candidate;
                nearestPeerDistance = distance;
            }

            Long previous = lastPerceivedAt.get(candidate.getUUID());
            if (previous == null || now - previous >= MEMORY_REPEAT_TICKS) {
                boolean newContact = previous == null;
                mind.experience(new Experience(
                        now,
                        Experience.Kind.SOCIAL_OBSERVATION,
                        "visual_contact_with_pac_subject",
                        candidate.getUUID(),
                        Map.of(
                                "familiarity", newContact ? 0.25D : 0.16D,
                                "novelty", newContact ? 0.75D : 0.08D,
                                "personal_relevance", 0.60D
                        )
                ));
                rememberContactTime(candidate.getUUID(), now);
            }
        }
        visibleSubjectId = nearestPeer == null ? null : nearestPeer.getUUID();
    }

    /**
     * Stores only a surface that has already passed the subject's visual-ray
     * and line-of-sight checks. The bounded location cache prevents repeated
     * identical rays from flooding autobiographical memory.
     */
    void rememberVisibleSurface(BlockPos supportPosition, String context) {
        if (level().isClientSide || !(level() instanceof ServerLevel serverLevel)
                || supportPosition == null || context == null || context.isBlank()) {
            return;
        }

        String dimensionId = serverLevel.dimension().location().toString();
        long positionKey = supportPosition.asLong();
        String surfaceKey = surfaceMemoryKey(dimensionId, positionKey);
        long now = serverLevel.getGameTime();
        SeenSurface previous = lastSeenSurfaces.get(surfaceKey);
        if (previous != null && previous.context.equals(context)
                && now - previous.lastSeenAt < SURFACE_REPEAT_TICKS) {
            return;
        }

        boolean newOrChanged = previous == null || !previous.context.equals(context);
        double novelty = newOrChanged ? 0.85D : 0.18D;
        mind.experience(new Experience(
                now,
                Experience.Kind.PERCEPTION,
                "visible_surface:" + dimensionId + ":" + context + "@" + supportPosition.getX()
                        + "," + supportPosition.getY() + "," + supportPosition.getZ(),
                null,
                Map.of(
                        "novelty", novelty,
                        "personal_relevance", 0.35D,
                        "urgency", 0.05D
                )
        ));
        mind.recordWorldRelation(
                "surface:" + surfaceKey, "has_material", context,
                true, 0.94D, "direct_visual_ray", now);

        lastSeenSurfaces.remove(surfaceKey);
        lastSeenSurfaces.put(surfaceKey,
                new SeenSurface(dimensionId, positionKey, context, now));
        while (lastSeenSurfaces.size() > MAX_TRACKED_VISIBLE_SURFACES) {
            Iterator<String> iterator = lastSeenSurfaces.keySet().iterator();
            if (!iterator.hasNext()) break;
            iterator.next();
            iterator.remove();
        }
    }

    void registerAuditoryListener(ServerLevel level) {
        if (level == null || level.isClientSide || isRemoved()) return;
        if (auditoryListenerLevel == level) return;
        if (auditoryListenerLevel != null) {
            auditoryEventListener.remove(auditoryListenerLevel);
        }
        auditoryEventListener.add(level);
        auditoryListenerLevel = level;
    }

    void moveAuditoryListener(ServerLevel level) {
        if (level == null || level.isClientSide) return;
        if (auditoryListenerLevel == null) {
            registerAuditoryListener(level);
        } else if (auditoryListenerLevel == level) {
            auditoryEventListener.move(level);
        }
    }

    void unregisterAuditoryListener(ServerLevel level) {
        if (auditoryListenerLevel == null) return;
        if (level == null || auditoryListenerLevel == level) {
            auditoryEventListener.remove(auditoryListenerLevel);
            auditoryListenerLevel = null;
        }
    }

    /** Stores a short-lived, position-only sound cue for idle attention. */
    void onAuditoryCue(Vec3 sourcePosition, long gameTime) {
        if (level().isClientSide || sourcePosition == null
                || !(level() instanceof ServerLevel serverLevel)
                || !serverLevel.getServer().isSameThread()) {
            return;
        }
        pendingAuditoryCue = sourcePosition;
        pendingAuditoryCueAt = gameTime;
        mind.experience(new Experience(
                gameTime,
                Experience.Kind.MEMORY_CUE,
                "attended_to_auditory_event",
                null,
                Map.of("relevance", 0.62D, "novelty", 0.35D, "personal_relevance", 0.45D)
        ));
    }

    /** Consumes one recent sound direction; stale cues never become a permanent target. */
    Vec3 consumeRecentAuditoryCue(long gameTime) {
        Vec3 cue = pendingAuditoryCue;
        long occurredAt = pendingAuditoryCueAt;
        pendingAuditoryCue = null;
        pendingAuditoryCueAt = Long.MIN_VALUE;
        if (cue == null || occurredAt > gameTime || gameTime - occurredAt > 40L) return null;
        return cue;
    }

    private void rememberContactTime(UUID playerId, long gameTime) {
        if (!lastPerceivedAt.containsKey(playerId)
                && lastPerceivedAt.size() >= MAX_TRACKED_CONTACTS) {
            UUID oldest = lastPerceivedAt.entrySet().stream()
                    .min(Map.Entry.comparingByValue())
                    .map(Map.Entry::getKey)
                    .orElse(null);
            if (oldest != null) lastPerceivedAt.remove(oldest);
        }
        lastPerceivedAt.put(playerId, gameTime);
    }

    /** Requests a visible player contact for a queued addressed message. */
    public void requestConversationContact(ServerPlayer player) {
        if (level().isClientSide || player == null
                || !(level() instanceof ServerLevel serverLevel)
                || !serverLevel.getServer().isSameThread()) {
            return;
        }
        behaviorController.requestSocialContact(this, player);
    }

    public void confirmConversationContact(UUID speakerId) {
        if (level().isClientSide) return;
        behaviorController.confirmSocialContact(speakerId);
    }

    public boolean hasPendingConversationContact() {
        return behaviorController.hasPendingSocialContact();
    }

    public void applyLanguageIntent(UUID speakerId, PACLanguageRuntime.ActionIntent action) {
        applyLanguageIntent(speakerId, action, null);
    }

    public void applyLanguageIntent(
            UUID speakerId,
            PACLanguageRuntime.ActionIntent action,
            UUID visibleItemTargetId
    ) {
        if (level().isClientSide || !(level() instanceof ServerLevel serverLevel)) return;
        behaviorController.applyLanguageIntent(
                this, serverLevel, speakerId, action, visibleItemTargetId);
    }

    /**
     * Accepts a directly offered held stack after face-to-face contact.
     * Only the player's active hand is considered; a full inventory leaves
     * their stack untouched. No item is conjured or removed on a failed insert.
     */
    public int acceptOfferedItem(ServerPlayer giver) {
        if (level().isClientSide || giver == null || giver.level() != level()
                || !(level() instanceof ServerLevel serverLevel)
                || !serverLevel.getServer().isSameThread()
                || !PACSpeechNetwork.hasMutualContact(this, giver)) {
            return 0;
        }

        InteractionHand offeredHand = !giver.getItemInHand(InteractionHand.MAIN_HAND).isEmpty()
                ? InteractionHand.MAIN_HAND : InteractionHand.OFF_HAND;
        ItemStack held = giver.getItemInHand(offeredHand);
        if (held.isEmpty()) return 0;

        ItemStack offeredCopy = held.copy();
        int accepted = inventory.insert(held);
        if (accepted <= 0) return 0;
        held.shrink(accepted);
        if (held.isEmpty()) giver.setItemInHand(offeredHand, ItemStack.EMPTY);

        String itemId = net.minecraft.core.registries.BuiltInRegistries.ITEM
                .getKey(offeredCopy.getItem()).toString();
        mind.experience(new Experience(
                serverLevel.getGameTime(),
                Experience.Kind.DISCOVERY,
                "accepted_player_offer:" + itemId,
                giver.getUUID(),
                Map.of(
                        "novelty", 0.7D,
                        "personal_relevance", 0.8D,
                        "warmth", 0.75D,
                        "quantity", (double) accepted
                )
        ));
        playSound(SoundEvents.ITEM_PICKUP, 0.18F,
                (getRandom().nextFloat() - getRandom().nextFloat()) * 0.7F + 1.0F);
        return accepted;
    }

    /** The container backing the subject's remote inventory/workbench menus. */
    net.minecraft.world.SimpleContainer craftingInventoryContainer() {
        return inventory.container();
    }

    /** Attempts to store a crafting remainder without consuming the caller's stack. */
    int insertCraftingRemainder(ItemStack stack) {
        return inventory.insert(stack);
    }

    /** A successful player crafting demonstration becomes this subject's private memory. */
    void rememberCraftingRecipe(ResourceLocation recipeId, ItemStack result) {
        if (level().isClientSide || recipeId == null || result == null || result.isEmpty()
                || !(level() instanceof ServerLevel serverLevel)) {
            return;
        }
        String resultId = net.minecraft.core.registries.BuiltInRegistries.ITEM
                .getKey(result.getItem()).toString();
        mind.experience(new Experience(
                serverLevel.getGameTime(),
                Experience.Kind.DISCOVERY,
                "learned_crafting_recipe:" + recipeId + "|result:" + resultId,
                null,
                Map.of(
                        "novelty", 0.9D,
                        "personal_relevance", 0.85D,
                        "reliability", 0.85D,
                        "quantity", (double) result.getCount()
                )
        ));
    }

    public boolean hasLearnedCraftingRecipe(ResourceLocation recipeId) {
        if (recipeId == null) return false;
        String prefix = "learned_crafting_recipe:" + recipeId + "|";
        return mind.hasExperienceConceptPrefix(Experience.Kind.DISCOVERY, prefix);
    }

    /** Lists only recipe IDs personally recorded by this subject's own demonstrations. */
    public List<ResourceLocation> learnedCraftingRecipeIds() {
        String prefix = "learned_crafting_recipe:";
        java.util.LinkedHashSet<ResourceLocation> recipeIds = new java.util.LinkedHashSet<>();
        for (String concept : mind.experienceConceptsWithPrefix(
                Experience.Kind.DISCOVERY, prefix, 64)) {
            int separator = concept.indexOf('|', prefix.length());
            if (separator < 0) continue;
            ResourceLocation recipeId = ResourceLocation.tryParse(
                    concept.substring(prefix.length(), separator));
            if (recipeId != null) recipeIds.add(recipeId);
        }
        return List.copyOf(recipeIds);
    }

    void recordCraftedRecipeUse(ResourceLocation recipeId, ItemStack result) {
        if (level().isClientSide || recipeId == null || result == null || result.isEmpty()
                || !(level() instanceof ServerLevel serverLevel)) {
            return;
        }
        String itemId = net.minecraft.core.registries.BuiltInRegistries.ITEM
                .getKey(result.getItem()).toString();
        mind.experience(new Experience(
                serverLevel.getGameTime(),
                Experience.Kind.DISCOVERY,
                "crafted_learned_recipe:" + recipeId + "|result:" + itemId,
                null,
                Map.of(
                        "novelty", 0.35D,
                        "personal_relevance", 0.7D,
                        "reliability", 0.95D,
                        "quantity", (double) result.getCount()
                )
        ));
    }

    public boolean canStoreItem(ItemStack stack) {
        return inventory.canAccept(stack);
    }

    public void selectHotbarSlot(int slot) {
        inventory.selectHotbarSlot(slot);
    }

    public int selectedHotbarSlot() {
        return inventory.selectedHotbarSlot();
    }

    public ItemStack selectedHotbarItem() {
        return inventory.selectedStack();
    }

    public ItemStack offhandItem() {
        return inventory.offhandStack();
    }

    /** Takes only a currently visible item when the body has physically reached it. */
    public boolean pickUpVisibleItem(ItemEntity itemEntity) {
        if (level().isClientSide || itemEntity == null || itemEntity.isRemoved()
                || itemEntity.level() != level()
                || distanceToSqr(itemEntity) > 2.25D
                || !PACPerspective.hasClearLineOfSight(
                        level(), this, itemEntity.getBoundingBox().getCenter())) {
            return false;
        }

        ItemStack original = itemEntity.getItem();
        if (original.isEmpty() || !inventory.canAccept(original)) return false;
        int accepted = inventory.insert(original);
        if (accepted <= 0) return false;

        if (accepted >= original.getCount()) {
            itemEntity.discard();
        } else {
            ItemStack remainder = original.copy();
            remainder.shrink(accepted);
            itemEntity.setItem(remainder);
        }

        playSound(SoundEvents.ITEM_PICKUP, 0.18F,
                (getRandom().nextFloat() - getRandom().nextFloat()) * 0.7F + 1.0F);
        mind.experience(new Experience(
                level().getGameTime(),
                Experience.Kind.DISCOVERY,
                "picked_up_item:" + net.minecraft.core.registries.BuiltInRegistries.ITEM
                        .getKey(original.getItem()),
                null,
                Map.of(
                        "novelty", 0.65D,
                        "personal_relevance", 0.65D,
                        "urgency", 0.05D,
                        "quantity", (double) accepted
                )
        ));
        return true;
    }

    public int inventoryOccupiedSlots() {
        return inventory.occupiedSlots();
    }

    public int inventoryItemCount() {
        return inventory.itemCount();
    }

    /** Counts this subject's own stored blocks in PAC Lab's material channels. */
    public int inventoryMaterialCount(int materialSlot) {
        return inventory.countMaterial(materialSlot);
    }

    public PACBehaviorController.VisibleCollectibleItem nearestVisibleCollectible() {
        if (level().isClientSide || !(level() instanceof ServerLevel serverLevel)) return null;
        return behaviorController.nearestVisibleCollectible(this, serverLevel);
    }

    public String describeNearestVisibleCollectible() {
        PACBehaviorController.VisibleCollectibleItem item = nearestVisibleCollectible();
        return item == null ? "none" : item.description();
    }

    public String describeInventory() {
        return inventory.describeContents();
    }

    long lastPeerConversationAt(UUID peerId) {
        return lastPeerConversationAt.getOrDefault(peerId, 0L);
    }

    void markPeerConversationAt(UUID peerId, long gameTime) {
        if (peerId == null) return;
        lastPeerConversationAt.put(peerId, gameTime);
        if (lastPeerConversationAt.size() > MAX_TRACKED_CONTACTS) {
            UUID oldest = lastPeerConversationAt.entrySet().stream()
                    .min(Map.Entry.comparingByValue())
                    .map(Map.Entry::getKey)
                    .orElse(null);
            if (oldest != null) lastPeerConversationAt.remove(oldest);
        }
    }

    @Override
    public InteractionResult mobInteract(Player player, InteractionHand hand) {
        if (level().isClientSide) return InteractionResult.SUCCESS;
        if (!(player instanceof ServerPlayer serverPlayer) || hand != InteractionHand.MAIN_HAND) {
            return InteractionResult.CONSUME;
        }
        if (serverPlayer.isShiftKeyDown()) {
            PACMind.MindSnapshot state = mind.snapshot();
            PACReasoningCore.ReasoningSnapshot cognition = mind.reasoningCore().snapshot();
            String brainDiagnostics = brainState.hasDiagnostics()
                    ? " | PACBrain memory: " + brainState.occupiedMemorySlots() + "/32"
                    + " | salience: " + String.format(java.util.Locale.ROOT, "%.3f",
                            brainState.attentionSalience())
                    + " | workspace [self, vision, reticle, feedback]: "
                    + formatWorkspace(brainState.workspaceWeights())
                    : " | PACBrain: not probed";
            serverPlayer.displayClientMessage(Component.literal(
                    getDisplayName().getString()
                            + " | memories: " + state.autobiographicalEpisodeCount()
                            + " | beliefs: " + cognition.beliefCount()
                            + " | hypotheses: " + cognition.hypothesisCount()
                            + " | active cognitive goals: " + cognition.activeGoalCount()
                            + " | known contacts: " + state.knownRelationships()
                            + " | learned action contexts: " + mind.learnedActionContexts()
                            + " | control contexts: " + mind.learnedControlContexts()
                            + " | internal inventory: " + inventoryOccupiedSlots() + "/41 slots, hotbar="
                            + (selectedHotbarSlot() + 1) + ", " + inventoryItemCount() + " items"
                            + " | uncertainty: " + String.format(java.util.Locale.ROOT, "%.2f",
                            state.affect().uncertainty())
                            + brainDiagnostics
            ), false);
            return InteractionResult.CONSUME;
        }
        // A click signals social attention. Inventory and equipment are private state.
        requestConversationContact(serverPlayer);
        return InteractionResult.CONSUME;
    }

    private static String formatWorkspace(float[] weights) {
        return String.format(java.util.Locale.ROOT, "[%.2f, %.2f, %.2f, %.2f]",
                weights[0], weights[1], weights[2], weights[3]);
    }

    @Override
    public void addAdditionalSaveData(CompoundTag tag) {
        super.addAdditionalSaveData(tag);
        tag.put("pac_mind", mind.save());
        tag.put("pac_brain_state", brainState.save());
        languageState.save(tag);
        conversationState.save(tag);
        tag.put("pac_conflict", conflictController.save());
        inventory.save(tag);

        CompoundTag peerConversationTimes = new CompoundTag();
        lastPeerConversationAt.forEach((id, time) ->
                peerConversationTimes.putLong(id.toString(), time));
        tag.put("pac_peer_conversation_times", peerConversationTimes);

        CompoundTag contactTimes = new CompoundTag();
        lastPerceivedAt.forEach((id, time) -> contactTimes.putLong(id.toString(), time));
        tag.put("pac_last_perceived_at", contactTimes);

        ListTag visibleSurfaces = new ListTag();
        lastSeenSurfaces.forEach((key, seen) -> {
            CompoundTag item = new CompoundTag();
            item.putString("dimension", seen.dimension());
            item.putLong("position", seen.position());
            item.putString("context", seen.context());
            item.putLong("lastSeenAt", seen.lastSeenAt());
            visibleSurfaces.add(item);
        });
        tag.put("pac_visible_surfaces", visibleSurfaces);
    }

    @Override
    public void readAdditionalSaveData(CompoundTag tag) {
        super.readAdditionalSaveData(tag);
        if (tag.contains("pac_mind", Tag.TAG_COMPOUND)) {
            mind = PACMind.load(
                    tag.getCompound("pac_mind"),
                    level().dimension().location().toString());
        } else {
            mind = new PACMind(getUUID());
        }
        inventory.load(tag);
        brainState.load(tag.contains("pac_brain_state", Tag.TAG_COMPOUND)
                ? tag.getCompound("pac_brain_state") : new CompoundTag());
        languageState.load(tag.contains("pac_language_state", Tag.TAG_COMPOUND)
                ? tag.getCompound("pac_language_state") : new CompoundTag());
        conversationState.load(tag);
        conflictController.load(tag.getCompound("pac_conflict"));

        lastPeerConversationAt.clear();
        CompoundTag peerConversationTimes = tag.getCompound("pac_peer_conversation_times");
        for (String key : peerConversationTimes.getAllKeys()) {
            try {
                lastPeerConversationAt.put(UUID.fromString(key), peerConversationTimes.getLong(key));
            } catch (IllegalArgumentException ignored) {
                // Ignore malformed legacy peer-cooldown keys.
            }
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
        lastSeenSurfaces.clear();
        ListTag visibleSurfaces = tag.getList("pac_visible_surfaces", Tag.TAG_COMPOUND);
        String currentDimension = level().dimension().location().toString();
        for (int index = 0; index < visibleSurfaces.size()
                && lastSeenSurfaces.size() < MAX_TRACKED_VISIBLE_SURFACES; index++) {
            CompoundTag item = visibleSurfaces.getCompound(index);
            String context = item.getString("context");
            if (context.isBlank()) continue;
            // Earlier PAC saves did not store a dimension. Attribute those
            // legacy observations to the dimension in which the entity loads.
            String dimensionId = resolveSavedSurfaceDimension(
                    item.contains("dimension", Tag.TAG_STRING) ? item.getString("dimension") : null,
                    currentDimension);
            long position = item.getLong("position");
            lastSeenSurfaces.put(surfaceMemoryKey(dimensionId, position),
                    new SeenSurface(dimensionId, position, context, item.getLong("lastSeenAt")));
        }

        getPersistentData().putBoolean("pac_subject", true);
        if (level() instanceof ServerLevel serverLevel) {
            String restoredName = PACTribeData.get(serverLevel.getServer()).displayName(getUUID());
            if (restoredName != null
                    && (getCustomName() == null || !restoredName.equals(getCustomName().getString()))) {
                setCustomName(Component.literal(restoredName));
                setCustomNameVisible(true);
            }
        }
    }

    @Override
    public Packet<ClientGamePacketListener> getAddEntityPacket() {
        return NetworkHooks.getEntitySpawningPacket(this);
    }

    /**
     * Performs a vanilla jump only when a currently visible route is blocked by
     * a low, climbable obstacle. The test uses a short forward body ray and a
     * clear landing volume; it never searches unseen terrain for a jump target.
     */
    public boolean tryJumpForVisibleObstacle(Vec3 visibleTarget) {
        if (level().isClientSide || visibleTarget == null || !isAlive()
                || !onGround() || isInWaterOrBubble() || isPassenger()
                || tickCount - lastObstacleJumpTick < 8) {
            return false;
        }

        Vec3 horizontal = visibleTarget.subtract(position());
        horizontal = new Vec3(horizontal.x, 0.0D, horizontal.z);
        if (horizontal.lengthSqr() < 1.0E-6D) return false;
        Vec3 direction = horizontal.normalize();

        Vec3 rayStart = position().add(0.0D, 0.22D, 0.0D);
        Vec3 rayEnd = rayStart.add(direction.scale(0.85D)).add(0.0D, 0.52D, 0.0D);
        BlockHitResult obstacle = level().clip(new ClipContext(
                rayStart,
                rayEnd,
                ClipContext.Block.COLLIDER,
                ClipContext.Fluid.NONE,
                this
        ));
        if (obstacle.getType() != HitResult.Type.BLOCK) return false;

        BlockPos obstaclePos = obstacle.getBlockPos();
        var obstacleState = level().getBlockState(obstaclePos);
        var shape = obstacleState.getCollisionShape(level(), obstaclePos);
        if (shape.isEmpty()) return false;
        double topY = obstaclePos.getY() + shape.max(Direction.Axis.Y);
        double rise = topY - getY();
        // Vanilla step-height handles lower ledges. Jump only for an obstacle
        // above that limit and no more than a single block above the feet.
        if (rise <= 0.62D || rise > 1.08D) return false;

        AABB landingBody = getBoundingBox()
                .move(direction.scale(1.05D))
                .move(0.0D, rise + 0.02D, 0.0D);
        if (!level().noCollision(this, landingBody)) return false;

        jumpFromGround();
        lastObstacleJumpTick = tickCount;
        brainAction.recordJump();
        return true;
    }

    /**
     * Issues one player-paced movement command. Walking uses the player baseline;
     * sprinting toggles LivingEntity's native +30% speed modifier instead of
     * multiplying the MoveControl coefficient a second time.
     */
    public void moveWithPlayerPace(double x, double y, double z, boolean sprint) {
        boolean useSprint = sprint && isAlive() && onGround()
                && !isInWaterOrBubble() && !isPassenger();
        if (isSprinting() != useSprint) {
            setSprinting(useSprint);
        }
        getMoveControl().setWantedPosition(
                x, y, z, PACMovementPolicy.PLAYER_WALK_MOVE_MODIFIER
        );
        brainAction.recordMoveTarget(this, x, z, useSprint);
    }

    /** Stops motor output and removes the sprint modifier immediately. */
    public void stopPlayerMovement() {
        if (isSprinting()) {
            setSprinting(false);
        }
        setSpeed(0.0F);
        getMoveControl().setWantedPosition(getX(), getY(), getZ(), 0.0D);
        brainAction.recordStop();
    }

    /** Records the horizontal component of the smoothed swim motor output. */
    void recordSwimMotor(Vec3 velocity) {
        if (velocity == null) {
            brainAction.recordStop();
            return;
        }
        brainAction.recordMoveTarget(velocity.x, velocity.z, false);
    }

    /** Snapshot of the last motor command actually issued by the Java controller. */
    public float[] brainActionSnapshot() {
        return brainAction.snapshot();
    }

    public PACMind mind() {
        return mind;
    }

    /** Per-subject recurrent and associative state reserved for PACBrain inference. */
    public PACBrainStateData brainState() {
        return brainState;
    }

    /** Private recurrent context for PAC's conversational language model. */
    public PACLanguageStateData languageState() {
        return languageState;
    }

    /** Private short-term dialogue context, saved with this subject only. */
    public PACConversationStateData conversationState() {
        return conversationState;
    }

    public String describeCurrentAction() {
        return behaviorController.describeCurrentAction();
    }

    public String describeCurrentDestination() {
        return behaviorController.describeCurrentDestination(this);
    }

    UUID visiblePlayerId() {
        return visiblePlayerId;
    }

    UUID visibleSubjectId() {
        return visibleSubjectId;
    }

    static String resolveSavedSurfaceDimension(String storedDimension, String currentDimension) {
        return PACSurfaceMemoryKey.resolveSavedDimension(storedDimension, currentDimension);
    }

    static String surfaceMemoryKey(String dimensionId, long position) {
        return PACSurfaceMemoryKey.create(dimensionId, position);
    }

    private record SeenSurface(
            String dimension, long position, String context, long lastSeenAt
    ) {
    }
}
