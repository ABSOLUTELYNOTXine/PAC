package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.core.PACCausalModel;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.tags.BlockTags;
import net.minecraft.tags.FluidTags;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.entity.monster.Monster;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.UUID;

/**
 * One intention arbiter and one motor controller for a PAC subject.
 *
 * The controller selects only between currently available, perceived affordances.
 * It issues direct movement targets through MoveControl; it deliberately does
 * not call pathfinding or inspect remote map geometry. Collision and progress
 * are returned as outcomes to that subject's own mind.
 */
public final class PACBehaviorController {
    private static final double[] HORIZONTAL_OFFSETS = {-36.0D, -18.0D, 0.0D, 18.0D, 36.0D};
    private static final float[] DOWNWARD_PITCHES = {8.0F, 18.0F, 28.0F};
    private static final double[] SAMPLE_DISTANCES = {4.0D, 7.5D, 11.0D};
    private static final double VISUAL_RANGE = 12.0D;
    private static final int MAX_VISIBLE_TARGETS = 10;
    private static final int DECISION_INTERVAL_TICKS = 10;
    private static final int MAX_EXPLORE_TICKS = 220;
    private static final int MAX_SOCIAL_TICKS = 160;
    private static final int STUCK_TICKS = 60;
    private static final int MAX_FOLLOW_TARGET_LOST_TICKS = 200;
    private static final double ITEM_PERCEPTION_RANGE = 10.0D;
    private static final double ITEM_PICKUP_DISTANCE_SQUARED = 2.25D;
    private static final int MAX_ITEM_APPROACH_TICKS = 140;
    private static final double SOCIAL_DRIVE_THRESHOLD = 0.54D;
    private static final double SOCIAL_STOP_DISTANCE_SQUARED = 9.0D;
    private static final double EXPLORE_STOP_DISTANCE_SQUARED = 3.0D;
    private static final double TRIBE_FOLLOW_START_DISTANCE_SQUARED = 36.0D;
    private static final double TRIBE_FOLLOW_STOP_DISTANCE_SQUARED = 6.25D;
    private static final double TRIBE_FORMATION_RADIUS = 2.4D;

    private Intent intent = Intent.NONE;
    private BlockPos destination;
    private Vec3 destinationPoint;
    private String actionContext;
    private PACCausalModel.Prediction prediction;
    private UUID socialTargetId;
    private UUID pendingSocialTargetId;
    private UUID itemTargetId;
    private Vec3 waterTarget;
    private int nextWaterSurveyTick;
    private boolean followingTribeLeader;
    private UUID followingSpeakerId;
    private int followingSpeakerLostTicks;
    private boolean explicitlyStopped;
    private int actionStartedAt;
    private int nextDecisionTick;
    private int nextLookChangeTick;
    private int ticksWithoutProgress;
    private double startingDistance;
    private double lastDistance;

    /** Called once per server tick after current visual input has been recorded. */
    public void tick(PACSubjectEntity subject, ServerLevel level) {
        if (subject == null || level == null || !subject.isAlive()) return;

        if (subject.isInWaterOrBubble()) {
            if (subject.isInWater()) {
                tickWaterMovement(subject, level);
            } else {
                // Bubble columns keep their native vertical impulse. Preserve the
                // interrupted intention so the subject can resume after surfacing.
                subject.stopPlayerMovement();
            }
            return;
        }
        waterTarget = null;

        if (pendingSocialTargetId != null) {
            ServerPlayer pendingTarget = level.getServer().getPlayerList().getPlayer(pendingSocialTargetId);
            if (pendingTarget == null || pendingTarget.level() != level
                    || !pendingTarget.isAlive() || pendingTarget.isSpectator()
                    || subject.distanceToSqr(pendingTarget) > 48.0D * 48.0D) {
                pendingSocialTargetId = null;
            } else {
                subject.getLookControl().setLookAt(pendingTarget, 10.0F, 8.0F);
                if (!PACPerspective.canPerceiveEntity(subject, pendingTarget, 48.0D)) {
                    if (intent != Intent.APPROACH_VISIBLE_PLAYER
                            || !pendingTarget.getUUID().equals(socialTargetId)) {
                        interruptCurrentIntent(subject);
                    }
                    stopMotor(subject);
                    return;
                }
                if (subject.distanceToSqr(pendingTarget) <= SOCIAL_STOP_DISTANCE_SQUARED) {
                    if (intent == Intent.APPROACH_VISIBLE_PLAYER
                            && pendingTarget.getUUID().equals(socialTargetId)) {
                        finishSocialApproach(subject);
                    } else {
                        interruptCurrentIntent(subject);
                        stopMotor(subject);
                    }
                    return;
                }
                if (intent != Intent.APPROACH_VISIBLE_PLAYER
                        || !pendingTarget.getUUID().equals(socialTargetId)) {
                    interruptCurrentIntent(subject);
                    beginSocialApproach(subject, pendingTarget);
                }
            }
        }
        if (tickTribeCohesion(subject, level)) {
            return;
        }
        if (tickExplicitSpeakerFollow(subject, level)) {
            return;
        }
        if (explicitlyStopped) {
            stopMotor(subject);
            return;
        }
        if (intent != Intent.NONE) {
            executeCurrentIntent(subject, level);
            return;
        }
        if (subject.isPassenger() || subject.getTarget() != null) {
            stopMotor(subject);
            return;
        }

        Vec3 auditoryCue = subject.consumeRecentAuditoryCue(level.getGameTime());
        if (auditoryCue != null) {
            // A sound interrupts only idle attention. Existing social, survival
            // and movement intentions remain intact.
            subject.stopPlayerMovement();
            subject.getLookControl().setLookAt(
                    auditoryCue.x, auditoryCue.y, auditoryCue.z, 8.0F, 6.0F);
            return;
        }

        ServerPlayer visiblePlayer = currentlyVisiblePlayer(subject, level);
        if (subject.tickCount >= nextDecisionTick) {
            nextDecisionTick = subject.tickCount + DECISION_INTERVAL_TICKS;
            ItemEntity visibleItem = currentlyVisibleItem(subject, level);
            if (visibleItem != null) {
                beginItemCollection(subject, visibleItem);
                return;
            }
            if (visiblePlayer != null
                    && subject.mind().motivationSnapshot().socialApproach() >= SOCIAL_DRIVE_THRESHOLD
                    && subject.distanceToSqr(visiblePlayer) > SOCIAL_STOP_DISTANCE_SQUARED) {
                beginSocialApproach(subject, visiblePlayer);
                return;
            }
            if (beginExploration(subject)) return;
        }

        updateIdleAttention(subject, visiblePlayer);
    }

    /** A queued direct message requests attention; movement starts after visual acquisition. */
    public void requestSocialContact(PACSubjectEntity subject, ServerPlayer target) {
        if (subject == null || target == null || !subject.isAlive()
                || target.level() != subject.level() || !target.isAlive() || target.isSpectator()
                || subject.distanceToSqr(target) > 48.0D * 48.0D) {
            return;
        }
        pendingSocialTargetId = target.getUUID();
        followingSpeakerId = null;
        followingSpeakerLostTicks = 0;
        explicitlyStopped = false;
        followingTribeLeader = false;
        subject.getLookControl().setLookAt(target, 10.0F, 8.0F);
        if (intent != Intent.APPROACH_VISIBLE_PLAYER
                || !target.getUUID().equals(socialTargetId)) {
            interruptCurrentIntent(subject);
        }
    }

    public void confirmSocialContact(UUID speakerId) {
        if (speakerId != null && speakerId.equals(pendingSocialTargetId)) {
            pendingSocialTargetId = null;
        }
    }

    public boolean hasPendingSocialContact() {
        return pendingSocialTargetId != null;
    }

    private boolean beginSocialApproach(PACSubjectEntity subject, ServerPlayer target) {
        if (!PACPerspective.canPerceiveEntity(subject, target, 48.0D)) return false;
        intent = Intent.APPROACH_VISIBLE_PLAYER;
        socialTargetId = target.getUUID();
        actionStartedAt = subject.tickCount;
        startingDistance = Math.sqrt(subject.distanceToSqr(target));
        lastDistance = startingDistance;
        ticksWithoutProgress = 0;
        return true;
    }

    /**
     * Three-dimensional water steering. It prefers a currently visible dry
     * shoreline; when none is visible it seeks the surface without snapping
     * velocity or discarding the interrupted land/social intention.
     */
    private void tickWaterMovement(PACSubjectEntity subject, ServerLevel level) {
        if (subject.tickCount >= nextWaterSurveyTick || waterTarget == null
                || subject.distanceToSqr(waterTarget) <= 1.5D) {
            List<VisibleGround> shore = sampleVisibleGround(subject, 0.5D);
            VisibleGround nearest = shore.stream()
                    .min((first, second) -> Double.compare(
                            subject.distanceToSqr(first.point()),
                            subject.distanceToSqr(second.point())))
                    .orElse(null);
            if (nearest != null) {
                waterTarget = nearest.point();
            } else {
                Vec3 eye = subject.getEyePosition();
                BlockHitResult surface = level.clip(new ClipContext(
                        eye, eye.add(0.0D, 20.0D, 0.0D),
                        ClipContext.Block.COLLIDER, ClipContext.Fluid.ANY, subject));
                if (surface.getType() == HitResult.Type.BLOCK
                        && surface.getLocation().y > eye.y + 0.15D) {
                    waterTarget = surface.getLocation();
                } else {
                    waterTarget = eye.add(0.0D, 2.5D, 0.0D);
                }
            }
            nextWaterSurveyTick = subject.tickCount + 20;
        }

        Vec3 target = waterTarget == null
                ? subject.getEyePosition().add(0.0D, 2.0D, 0.0D)
                : waterTarget;
        subject.getLookControl().setLookAt(
                target.x, target.y, target.z, 5.0F, 4.0F);
        subject.stopPlayerMovement();
        Vec3 steered = PACSwimControl.steer(
                subject.getDeltaMovement(), target.subtract(subject.position()));
        subject.setDeltaMovement(steered);
        subject.recordSwimMotor(steered);
        subject.hasImpulse = true;
    }

    private boolean beginExploration(PACSubjectEntity subject) {
        List<VisibleGround> visibleGround = sampleVisibleGround(subject);
        if (visibleGround.isEmpty()) return false;

        double curiosity = subject.mind().motivationSnapshot().curiosity();
        Candidate best = null;
        for (VisibleGround ground : visibleGround) {
            PACCausalModel.Prediction expected =
                    subject.mind().predictActionOutcome("walk_to", ground.context);
            double distance = Math.sqrt(subject.distanceToSqr(ground.point));
            double distancePreference = Math.min(1.0D, distance / VISUAL_RANGE);
            double uncertaintyBonus = (1.0D - expected.confidence()) * 0.12D;
            double score = expected.expectedEffect() * 0.48D
                    + uncertaintyBonus * curiosity + distancePreference * 0.07D
                    + ground.campScore * 0.22D
                    + subject.getRandom().nextDouble() * 0.04D;
            Candidate candidate = new Candidate(ground, expected, score);
            if (best == null || candidate.score > best.score) best = candidate;
        }
        if (best == null) return false;

        intent = Intent.EXPLORE_VISIBLE_SURFACE;
        destination = best.ground.feet;
        destinationPoint = best.ground.point;
        actionContext = best.ground.context;
        prediction = best.prediction;
        actionStartedAt = subject.tickCount;
        startingDistance = Math.sqrt(distanceToDestinationSquared(subject));
        lastDistance = startingDistance;
        ticksWithoutProgress = 0;
        return true;
    }

    private List<VisibleGround> sampleVisibleGround(PACSubjectEntity subject) {
        return sampleVisibleGround(subject, 12.25D);
    }

    private List<VisibleGround> sampleVisibleGround(
            PACSubjectEntity subject,
            double minimumDistanceSquared
    ) {
        Vec3 eye = subject.getEyePosition();
        Set<Long> seen = new HashSet<>();
        List<VisibleGround> candidates = new ArrayList<>();

        for (double yawOffset : HORIZONTAL_OFFSETS) {
            for (float pitch : DOWNWARD_PITCHES) {
                Vec3 direction = Vec3.directionFromRotation(
                        pitch, subject.getYHeadRot() + (float) yawOffset
                ).normalize();
                Vec3 rayEnd = eye.add(direction.scale(VISUAL_RANGE));
                BlockHitResult obstruction = subject.level().clip(new ClipContext(
                        eye, rayEnd, ClipContext.Block.COLLIDER,
                        ClipContext.Fluid.NONE, subject
                ));

                double visibleDistance = VISUAL_RANGE;
                if (obstruction.getType() == HitResult.Type.BLOCK) {
                    visibleDistance = Math.sqrt(eye.distanceToSqr(obstruction.getLocation())) - 0.45D;
                }

                for (double sampleDistance : SAMPLE_DISTANCES) {
                    if (sampleDistance >= visibleDistance) continue;
                    Vec3 sample = eye.add(direction.scale(sampleDistance));
                    Vec3 groundEnd = sample.add(0.0D, -VISUAL_RANGE, 0.0D);
                    BlockHitResult groundHit = subject.level().clip(new ClipContext(
                            sample, groundEnd, ClipContext.Block.COLLIDER,
                            ClipContext.Fluid.NONE, subject
                    ));
                    if (groundHit.getType() != HitResult.Type.BLOCK
                            || groundHit.getDirection() != Direction.UP) {
                        continue;
                    }

                    BlockPos feet = groundHit.getBlockPos().above();
                    BlockPos support = groundHit.getBlockPos();
                    BlockState supportState = subject.level().getBlockState(support);
                    Vec3 targetPoint = new Vec3(
                            feet.getX() + 0.5D, feet.getY() + 0.05D, feet.getZ() + 0.5D
                    );
                    if (subject.distanceToSqr(targetPoint) < minimumDistanceSquared
                            || subject.distanceToSqr(targetPoint) > VISUAL_RANGE * VISUAL_RANGE
                            || !PACPerspective.isInsideVisualRange(subject, targetPoint, VISUAL_RANGE)
                            || !PACPerspective.hasClearLineOfSight(subject.level(), subject, targetPoint)
                            || !supportState.blocksMotion()
                            || !subject.level().getFluidState(feet).isEmpty()
                            || !subject.level().getFluidState(feet.above()).isEmpty()
                            || !subject.level().getBlockState(feet).isAir()
                            || !subject.level().getBlockState(feet.above()).isAir()
                            || !subject.level().noCollision(subject, subject.getBoundingBox().move(
                                    targetPoint.x - subject.getX(),
                                    feet.getY() - subject.getY(),
                                    targetPoint.z - subject.getZ()))) {
                        continue;
                    }

                    subject.rememberVisibleSurface(support, groundContext(supportState));
                    if (seen.add(support.asLong())) {
                        candidates.add(new VisibleGround(
                                feet.immutable(), targetPoint, groundContext(supportState)
                        ));
                    }
                }
            }
        }

        // A limited random subset keeps visual sampling and motor evaluation bounded.
        for (int index = candidates.size() - 1; index > 0; index--) {
            int swap = subject.getRandom().nextInt(index + 1);
            VisibleGround item = candidates.get(index);
            candidates.set(index, candidates.get(swap));
            candidates.set(swap, item);
        }
        List<VisibleGround> bounded = candidates.size() > MAX_VISIBLE_TARGETS
                ? new ArrayList<>(candidates.subList(0, MAX_VISIBLE_TARGETS))
                : candidates;
        List<VisibleGround> assessed = new ArrayList<>(bounded.size());
        if (subject.level() instanceof ServerLevel serverLevel) {
            boolean canContributeToTribalScouting = serverLevel.dimension().equals(Level.OVERWORLD);
            PACTribeData tribe = canContributeToTribalScouting
                    ? PACTribeData.get(serverLevel.getServer()) : null;
            for (VisibleGround ground : bounded) {
                CampResources resources = surveyVisibleResources(subject, serverLevel, ground);
                double score = resources.score();
                assessed.add(new VisibleGround(ground.feet, ground.point, ground.context, score));
                if (tribe != null && tribe.memberIndex(subject.getUUID()) >= 0) {
                    tribe.considerCampSite(serverLevel.dimension().location().toString(),
                            ground.feet, score, subject.getUUID(),
                            resources.water, resources.wood, resources.food,
                            resources.stone, serverLevel.getGameTime());
                }
            }
        } else {
            assessed.addAll(bounded);
        }
        return assessed;
    }

    /**
     * Estimates campsite usefulness only from rays that start at the subject's
     * eye and end around a currently visible ground candidate. No block search,
     * heightmap, hidden container or remote chunk scan contributes.
     */
    private CampResources surveyVisibleResources(
            PACSubjectEntity subject, ServerLevel level, VisibleGround ground) {
        int water = 0;
        int wood = 0;
        int food = 0;
        int stone = 0;
        int open = 0;
        double[][] offsets = {
                {0.0D, 0.0D}, {3.0D, 0.0D}, {-3.0D, 0.0D},
                {0.0D, 3.0D}, {0.0D, -3.0D},
                {2.2D, 2.2D}, {-2.2D, 2.2D},
                {2.2D, -2.2D}, {-2.2D, -2.2D}
        };
        Vec3 eye = subject.getEyePosition();
        for (double[] offset : offsets) {
            Vec3 end = new Vec3(
                    ground.point.x + offset[0],
                    ground.point.y + 2.2D,
                    ground.point.z + offset[1]
            );
            BlockHitResult hit = level.clip(new ClipContext(
                    eye, end, ClipContext.Block.COLLIDER, ClipContext.Fluid.ANY, subject));
            if (hit.getType() != HitResult.Type.BLOCK) {
                open++;
                continue;
            }
            BlockPos hitPosition = hit.getBlockPos();
            BlockState state = level.getBlockState(hitPosition);
            if (level.getFluidState(hitPosition).is(FluidTags.WATER)) water++;
            if (state.is(BlockTags.LOGS) || state.is(BlockTags.LEAVES)) wood++;
            if (state.is(Blocks.SWEET_BERRY_BUSH) || state.is(Blocks.WHEAT)
                    || state.is(Blocks.CARROTS) || state.is(Blocks.POTATOES)
                    || state.is(Blocks.BEETROOTS) || state.is(Blocks.MELON)
                    || state.is(Blocks.PUMPKIN) || state.is(Blocks.BROWN_MUSHROOM)
                    || state.is(Blocks.RED_MUSHROOM)) food++;
            if (state.is(Blocks.STONE) || state.is(Blocks.COBBLESTONE)
                    || state.is(Blocks.ANDESITE) || state.is(Blocks.DIORITE)
                    || state.is(Blocks.GRANITE)) stone++;
        }

        int visibleThreats = level.getEntitiesOfClass(
                Monster.class,
                new AABB(ground.point, ground.point).inflate(6.0D),
                monster -> monster.isAlive()
                        && PACPerspective.canPerceiveEntity(subject, monster, 10.0D)
        ).size();
        double score = 0.12D
                + Math.min(2, water) * 0.15D
                + Math.min(3, wood) * 0.11D
                + Math.min(2, food) * 0.16D
                + Math.min(3, stone) * 0.06D
                + Math.min(4, open) * 0.025D
                - Math.min(3, visibleThreats) * 0.14D;
        return new CampResources(
                water, wood, food, stone, open, visibleThreats, clamp(score, 0.0D, 1.0D));
    }

    public void applyLanguageIntent(
            PACSubjectEntity subject,
            ServerLevel level,
            UUID speakerId,
            PACLanguageRuntime.ActionIntent action
    ) {
        applyLanguageIntent(subject, level, speakerId, action, null);
    }

    public void applyLanguageIntent(
            PACSubjectEntity subject,
            ServerLevel level,
            UUID speakerId,
            PACLanguageRuntime.ActionIntent action,
            UUID visibleItemTargetId
    ) {
        if (action == null || action == PACLanguageRuntime.ActionIntent.NONE
                || subject == null || level == null || speakerId == null) return;
        LivingEntity speaker = resolveLanguageSpeaker(subject, level, speakerId);
        if (speaker == null || !speaker.isAlive() || speaker.level() != level
                || (speaker instanceof ServerPlayer player && player.isSpectator())
                || !PACSpeechNetwork.hasMutualContact(subject, speaker)) return;

        switch (action) {
            case FOLLOW_SPEAKER -> {
                interruptCurrentIntent(subject);
                followingTribeLeader = false;
                explicitlyStopped = false;
                followingSpeakerId = speakerId;
                followingSpeakerLostTicks = 0;
                pendingSocialTargetId = null;
            }
            case STOP -> {
                interruptCurrentIntent(subject);
                followingSpeakerId = null;
                followingSpeakerLostTicks = 0;
                followingTribeLeader = false;
                pendingSocialTargetId = null;
                explicitlyStopped = true;
            }
            case COLLECT_VISIBLE_ITEM -> {
                // A language proposal is not permission to cancel another task.
                // Revalidate visibility and inventory capacity first; if the
                // target disappeared, leave the current intention untouched.
                // The model may only act on the exact entity captured in its
                // sensory prompt. Never substitute a different nearby item.
                ItemEntity item = currentlyVisibleItem(subject, level, visibleItemTargetId);
                if (item != null) {
                    interruptCurrentIntent(subject);
                    followingSpeakerId = null;
                    followingSpeakerLostTicks = 0;
                    explicitlyStopped = false;
                    beginItemCollection(subject, item);
                }
            }
            case NONE -> {
            }
        }
    }

    private boolean tickExplicitSpeakerFollow(PACSubjectEntity subject, ServerLevel level) {
        if (followingSpeakerId == null) return false;
        LivingEntity speaker = resolveFollowingSpeaker(subject, level, followingSpeakerId);
        if (speaker == null) {
            // A tribe member may briefly leave the loaded/perceived area. Keep
            // the order for a bounded interval rather than creating a remote route.
            boolean knownTribeMember =
                    PACTribeData.get(level.getServer()).memberIndex(followingSpeakerId) >= 0;
            if (!knownTribeMember || ++followingSpeakerLostTicks >= MAX_FOLLOW_TARGET_LOST_TICKS) {
                followingSpeakerId = null;
                followingSpeakerLostTicks = 0;
            }
            subject.stopPlayerMovement();
            return true;
        }
        followingSpeakerLostTicks = 0;

        subject.getLookControl().setLookAt(speaker, 9.0F, 7.0F);
        if (!PACPerspective.canPerceiveEntity(subject, speaker, 48.0D)) {
            subject.stopPlayerMovement();
            return true;
        }
        double distanceSquared = subject.distanceToSqr(speaker);
        if (distanceSquared <= 16.0D) {
            subject.stopPlayerMovement();
            return true;
        }

        Vec3 target = speaker.position();
        boolean sprint = distanceSquared >= 144.0D && subject.onGround();
        subject.tryJumpForVisibleObstacle(speaker.getEyePosition());
        subject.moveWithPlayerPace(target.x, target.y, target.z, sprint);
        return true;
    }

    private LivingEntity resolveLanguageSpeaker(
            PACSubjectEntity subject, ServerLevel level, UUID speakerId) {
        ServerPlayer player = level.getServer().getPlayerList().getPlayer(speakerId);
        if (player != null) {
            return player.level() == level && player.isAlive() && !player.isSpectator()
                    ? player : null;
        }
        return findNearbyTribeSubject(subject, level, speakerId, PACSocialContact.MAX_DISTANCE + 1.0D);
    }

    private LivingEntity resolveFollowingSpeaker(
            PACSubjectEntity subject, ServerLevel level, UUID speakerId) {
        ServerPlayer player = level.getServer().getPlayerList().getPlayer(speakerId);
        if (player != null) {
            return player.level() == level && player.isAlive() && !player.isSpectator()
                    ? player : null;
        }
        return findNearbyTribeSubject(subject, level, speakerId, 48.0D);
    }

    private PACSubjectEntity findNearbyTribeSubject(
            PACSubjectEntity subject, ServerLevel level, UUID subjectId, double range) {
        if (subject == null || level == null || subjectId == null || range <= 0.0D) return null;
        if (PACTribeData.get(level.getServer()).memberIndex(subjectId) < 0) return null;
        AABB area = subject.getBoundingBox().inflate(range);
        return level.getEntitiesOfClass(
                PACSubjectEntity.class,
                area,
                candidate -> candidate != subject
                        && candidate.isAlive()
                        && !candidate.isRemoved()
                        && candidate.getUUID().equals(subjectId)
        ).stream().findFirst().orElse(null);
    }

    private boolean tickTribeCohesion(PACSubjectEntity subject, ServerLevel level) {
        if (pendingSocialTargetId != null || followingSpeakerId != null || explicitlyStopped
                || intent == Intent.APPROACH_VISIBLE_PLAYER) return false;
        PACTribeData tribe = PACTribeData.get(level.getServer());
        UUID leaderId = tribe.leaderId();
        if (leaderId == null || leaderId.equals(subject.getUUID())) {
            if (followingTribeLeader) {
                subject.stopPlayerMovement();
                followingTribeLeader = false;
            }
            return false;
        }
        PACSubjectEntity leader = level.getEntitiesOfClass(
                PACSubjectEntity.class, subject.getBoundingBox().inflate(40.0D),
                candidate -> candidate.isAlive() && !candidate.isRemoved()
                        && leaderId.equals(candidate.getUUID())
        ).stream().findFirst().orElse(null);
        if (leader == null) {
            if (followingTribeLeader) {
                subject.stopPlayerMovement();
                followingTribeLeader = false;
                return true;
            }
            return false;
        }
        double leaderDistanceSquared = subject.distanceToSqr(leader);
        if (!followingTribeLeader && leaderDistanceSquared <= TRIBE_FOLLOW_START_DISTANCE_SQUARED) {
            return false;
        }
        if (!followingTribeLeader) {
            interruptCurrentIntent(subject);
            followingTribeLeader = true;
        }
        subject.getLookControl().setLookAt(leader, 9.0F, 7.0F);
        if (!PACPerspective.canPerceiveEntity(subject, leader, 40.0D)) {
            subject.stopPlayerMovement();
            return true;
        }
        int memberIndex = Math.max(1, tribe.memberIndex(subject.getUUID()));
        double angle = (memberIndex * Math.PI * 2.0D) / PACTribeData.INITIAL_TRIBE_SIZE;
        double targetX = leader.getX() + Math.cos(angle) * TRIBE_FORMATION_RADIUS;
        double targetZ = leader.getZ() + Math.sin(angle) * TRIBE_FORMATION_RADIUS;
        double targetDistanceSquared = subject.distanceToSqr(targetX, leader.getY(), targetZ);
        if (targetDistanceSquared <= TRIBE_FOLLOW_STOP_DISTANCE_SQUARED) {
            subject.stopPlayerMovement();
            followingTribeLeader = false;
            return true;
        }
        Vec3 target = new Vec3(targetX, leader.getY(), targetZ);
        boolean sprint = Math.sqrt(leaderDistanceSquared) >= 12.0D && subject.onGround();
        subject.tryJumpForVisibleObstacle(target);
        subject.moveWithPlayerPace(targetX, leader.getY(), targetZ, sprint);
        return true;
    }

    private void interruptCurrentIntent(PACSubjectEntity subject) {
        if (intent == Intent.EXPLORE_VISIBLE_SURFACE) {
            finishExploration(subject, false);
        } else if (intent == Intent.COLLECT_VISIBLE_ITEM) {
            finishItemCollection(subject);
        } else if (intent == Intent.APPROACH_VISIBLE_PLAYER) {
            finishSocialApproach(subject);
        } else if (intent != Intent.NONE) {
            stopMotor(subject);
            clearIntent();
        } else {
            stopMotor(subject);
        }
    }

    private void executeCurrentIntent(PACSubjectEntity subject, ServerLevel level) {
        if (intent == Intent.APPROACH_VISIBLE_PLAYER) {
            executeSocialApproach(subject, level);
        } else if (intent == Intent.COLLECT_VISIBLE_ITEM) {
            executeItemCollection(subject, level);
        } else if (intent == Intent.EXPLORE_VISIBLE_SURFACE) {
            executeExploration(subject);
        }
    }

    private void executeSocialApproach(PACSubjectEntity subject, ServerLevel level) {
        ServerPlayer target = socialTargetId == null ? null
                : level.getServer().getPlayerList().getPlayer(socialTargetId);
        boolean explicitlyAddressed = target != null
                && target.getUUID().equals(pendingSocialTargetId);
        if (target == null || target.level() != level || !target.isAlive() || target.isSpectator()
                || !PACPerspective.canPerceiveEntity(subject, target, 48.0D)
                || (!explicitlyAddressed
                && subject.mind().motivationSnapshot().socialApproach() < SOCIAL_DRIVE_THRESHOLD - 0.08D)) {
            finishSocialApproach(subject);
            return;
        }

        double distanceSquared = subject.distanceToSqr(target);
        subject.getLookControl().setLookAt(target, 7.0F, 4.0F);
        if (distanceSquared <= SOCIAL_STOP_DISTANCE_SQUARED
                || subject.tickCount - actionStartedAt >= MAX_SOCIAL_TICKS
                || updateProgress(distanceSquared)) {
            finishSocialApproach(subject);
            return;
        }
        Vec3 separation = target.position().subtract(subject.position());
        double horizontalSeparation = Math.max(1.0E-6D, separation.horizontalDistance());
        Vec3 targetMotion = target.getDeltaMovement();
        double radialTargetSpeed = (separation.x * targetMotion.x
                + separation.z * targetMotion.z) / horizontalSeparation;
        boolean sprint = PACMovementPolicy.shouldSprintForSocial(
                Math.sqrt(distanceSquared),
                radialTargetSpeed,
                subject.mind().motivationSnapshot().socialApproach(),
                subject.onGround()
        );
        subject.tryJumpForVisibleObstacle(target.getEyePosition());
        subject.moveWithPlayerPace(target.getX(), target.getY(), target.getZ(), sprint);
    }

    private void executeExploration(PACSubjectEntity subject) {
        if (destination == null || destinationPoint == null
                || !PACPerspective.isInsideVisualRange(subject, destinationPoint, VISUAL_RANGE + 1.0D)
                || !PACPerspective.hasClearLineOfSight(subject.level(), subject, destinationPoint)) {
            finishExploration(subject, false);
            return;
        }

        subject.getLookControl().setLookAt(
                destinationPoint.x, destinationPoint.y, destinationPoint.z, 7.0F, 4.0F
        );
        double distanceSquared = distanceToDestinationSquared(subject);
        boolean reached = distanceSquared <= EXPLORE_STOP_DISTANCE_SQUARED;
        boolean timedOut = subject.tickCount - actionStartedAt >= MAX_EXPLORE_TICKS;
        boolean stuck = updateProgress(distanceSquared);
        if (reached || timedOut || stuck) {
            finishExploration(subject, reached);
            return;
        }

        boolean sprint = PACMovementPolicy.shouldSprintForExploration(
                Math.sqrt(distanceSquared),
                subject.mind().motivationSnapshot().curiosity(),
                subject.onGround()
        );
        subject.tryJumpForVisibleObstacle(destinationPoint);
        subject.moveWithPlayerPace(
                destination.getX() + 0.5D, destination.getY(),
                destination.getZ() + 0.5D, sprint
        );
    }

    /** Captures the exact nearest item that is visible and storable at prompt time. */
    public VisibleCollectibleItem nearestVisibleCollectible(
            PACSubjectEntity subject, ServerLevel level) {
        if (subject == null || level == null || subject.level() != level) return null;
        ItemEntity item = currentlyVisibleItem(subject, level);
        if (item == null) return null;
        net.minecraft.world.item.ItemStack stack = item.getItem();
        net.minecraft.resources.ResourceLocation itemId = BuiltInRegistries.ITEM.getKey(stack.getItem());
        if (itemId == null || stack.isEmpty()) return null;
        double distance = Math.sqrt(subject.distanceToSqr(item));
        String description = itemId + " x" + stack.getCount()
                + " (" + String.format(Locale.ROOT, "%.1f blocks away", distance) + ")";
        return new VisibleCollectibleItem(item.getUUID(), description);
    }

    /** Describes the same prompt-time item snapshot returned by nearestVisibleCollectible. */
    public String describeNearestVisibleCollectible(PACSubjectEntity subject, ServerLevel level) {
        VisibleCollectibleItem item = nearestVisibleCollectible(subject, level);
        return item == null ? "none" : item.description();
    }

    private ItemEntity currentlyVisibleItem(
            PACSubjectEntity subject, ServerLevel level, UUID requiredEntityId) {
        if (requiredEntityId == null
                || !(level.getEntity(requiredEntityId) instanceof ItemEntity item)
                || !isCurrentlyVisibleCollectible(subject, level, item)) {
            return null;
        }
        return item;
    }

    private ItemEntity currentlyVisibleItem(PACSubjectEntity subject, ServerLevel level) {
        AABB area = subject.getBoundingBox().inflate(ITEM_PERCEPTION_RANGE);
        ItemEntity nearest = null;
        double nearestDistance = Double.MAX_VALUE;
        for (ItemEntity candidate : level.getEntitiesOfClass(ItemEntity.class, area)) {
            if (!isCurrentlyVisibleCollectible(subject, level, candidate)) continue;
            double distance = subject.distanceToSqr(candidate);
            if (distance < nearestDistance) {
                nearest = candidate;
                nearestDistance = distance;
            }
        }
        return nearest;
    }

    private boolean isCurrentlyVisibleCollectible(
            PACSubjectEntity subject, ServerLevel level, ItemEntity item) {
        if (subject == null || level == null || item == null || item.isRemoved()
                || item.level() != level || item.getItem().isEmpty()
                || !subject.canStoreItem(item.getItem())) {
            return false;
        }
        Vec3 point = item.getBoundingBox().getCenter();
        return subject.distanceToSqr(point) <= ITEM_PERCEPTION_RANGE * ITEM_PERCEPTION_RANGE
                && PACPerspective.isInsideVisualRange(subject, point, ITEM_PERCEPTION_RANGE)
                && PACPerspective.hasClearLineOfSight(level, subject, point);
    }

    public record VisibleCollectibleItem(UUID entityId, String description) {
        public VisibleCollectibleItem {
            if (entityId == null || description == null || description.isBlank()) {
                throw new IllegalArgumentException("A visible collectible needs an entity ID and description.");
            }
        }
    }

    private void beginItemCollection(PACSubjectEntity subject, ItemEntity item) {
        intent = Intent.COLLECT_VISIBLE_ITEM;
        itemTargetId = item.getUUID();
        actionStartedAt = subject.tickCount;
        lastDistance = Math.sqrt(subject.distanceToSqr(item));
        ticksWithoutProgress = 0;
    }

    private void executeItemCollection(PACSubjectEntity subject, ServerLevel level) {
        if (itemTargetId == null) {
            finishItemCollection(subject);
            return;
        }
        ItemEntity item = level.getEntitiesOfClass(
                ItemEntity.class,
                subject.getBoundingBox().inflate(ITEM_PERCEPTION_RANGE),
                candidate -> candidate.getUUID().equals(itemTargetId)
        ).stream().findFirst().orElse(null);
        if (item == null || item.isRemoved() || item.getItem().isEmpty()
                || !subject.canStoreItem(item.getItem())) {
            finishItemCollection(subject);
            return;
        }

        Vec3 point = item.getBoundingBox().getCenter();
        if (!PACPerspective.isInsideVisualRange(subject, point, ITEM_PERCEPTION_RANGE)
                || !PACPerspective.hasClearLineOfSight(level, subject, point)) {
            finishItemCollection(subject);
            return;
        }

        subject.getLookControl().setLookAt(point.x, point.y, point.z, 7.0F, 4.0F);
        double distanceSquared = subject.distanceToSqr(item);
        if (distanceSquared <= ITEM_PICKUP_DISTANCE_SQUARED) {
            subject.pickUpVisibleItem(item);
            finishItemCollection(subject);
            return;
        }
        if (subject.tickCount - actionStartedAt >= MAX_ITEM_APPROACH_TICKS
                || updateProgress(distanceSquared)) {
            finishItemCollection(subject);
            return;
        }
        double distance = Math.sqrt(distanceSquared);
        boolean sprint = PACMovementPolicy.shouldSprintForItem(
                distance, item.getAge(), item.lifespan, subject.onGround()
        );
        subject.tryJumpForVisibleObstacle(point);
        subject.moveWithPlayerPace(item.getX(), item.getY(), item.getZ(), sprint);
    }

    private void finishItemCollection(PACSubjectEntity subject) {
        stopMotor(subject);
        clearIntent();
        nextDecisionTick = subject.tickCount + DECISION_INTERVAL_TICKS;
    }

    private boolean updateProgress(double distanceSquared) {
        double distance = Math.sqrt(distanceSquared);
        if (lastDistance - distance > 0.0025D) {
            ticksWithoutProgress = 0;
        } else {
            ticksWithoutProgress++;
        }
        lastDistance = distance;
        return ticksWithoutProgress >= STUCK_TICKS;
    }

    private void finishSocialApproach(PACSubjectEntity subject) {
        stopMotor(subject);
        clearIntent();
        nextDecisionTick = subject.tickCount + DECISION_INTERVAL_TICKS;
    }

    private void finishExploration(PACSubjectEntity subject, boolean reached) {
        if (actionContext != null && prediction != null) {
            double finalDistance = Math.sqrt(distanceToDestinationSquared(subject));
            double observedEffect;
            if (reached) {
                observedEffect = 1.0D;
            } else if (startingDistance <= 0.001D) {
                observedEffect = -0.25D;
            } else {
                observedEffect = clamp(
                        (startingDistance - finalDistance) / startingDistance, -1.0D, 1.0D
                );
                if (ticksWithoutProgress >= STUCK_TICKS) {
                    observedEffect = Math.min(observedEffect, -0.25D);
                }
            }

            long now = subject.level().getGameTime();
            subject.mind().observeActionOutcome(
                    "walk_to", actionContext, prediction.expectedEffect(), observedEffect, now
            );
        }
        stopMotor(subject);
        clearIntent();
        // Reaching a destination creates a deliberate pause for looking around
        // and reconsidering the next need. Failed attempts retry sooner.
        int pauseTicks = reached
                ? 30 + subject.getRandom().nextInt(51)
                : 10 + subject.getRandom().nextInt(21);
        nextDecisionTick = subject.tickCount + pauseTicks;
    }

    private void stopCurrentAction(PACSubjectEntity subject, boolean recordPartialOutcome) {
        if (intent == Intent.EXPLORE_VISIBLE_SURFACE && recordPartialOutcome) {
            finishExploration(subject, false);
        } else if (intent == Intent.APPROACH_VISIBLE_PLAYER) {
            finishSocialApproach(subject);
        } else {
            stopMotor(subject);
            clearIntent();
        }
    }

    private void stopMotor(PACSubjectEntity subject) {
        subject.stopPlayerMovement();
    }

    private void clearIntent() {
        intent = Intent.NONE;
        destination = null;
        destinationPoint = null;
        actionContext = null;
        prediction = null;
        socialTargetId = null;
        itemTargetId = null;
        ticksWithoutProgress = 0;
    }

    private ServerPlayer currentlyVisiblePlayer(PACSubjectEntity subject, ServerLevel level) {
        UUID playerId = subject.visiblePlayerId();
        if (playerId == null) return null;
        ServerPlayer player = level.getServer().getPlayerList().getPlayer(playerId);
        if (player == null || !PACSocialContact.isEligibleConversationPlayer(
                player.level() == level, player.isAlive(), player.isSpectator(), player.isCreative())
                || !PACPerspective.canPerceiveEntity(subject, player, 48.0D)) {
            return null;
        }
        return player;
    }

    /** Describes only the currently selected intention, not a hidden route plan. */
    public String describeCurrentAction(boolean russian) {
        return switch (intent) {
            case NONE -> russian
                    ? "Сейчас у меня нет активного действия. Я осматриваю то, что находится вокруг."
                    : "I do not have an active action right now. I am looking around at what is nearby.";
            case EXPLORE_VISIBLE_SURFACE -> russian
                    ? "Я исследую участок поверхности, который сейчас вижу."
                    : "I am exploring a patch of ground that I can currently see.";
            case APPROACH_VISIBLE_PLAYER -> russian
                    ? "Я приближаюсь к игроку, которого сейчас вижу."
                    : "I am approaching a player that I can currently see.";
            case COLLECT_VISIBLE_ITEM -> russian
                    ? "Я пытаюсь подобрать предмет, который заметил рядом."
                    : "I am trying to collect an item that I noticed nearby.";
        };
    }

    /** Gives a coarse direction from the live visible target, never a remembered remote coordinate. */
    public String describeCurrentDestination(PACSubjectEntity subject, boolean russian) {
        return switch (intent) {
            case EXPLORE_VISIBLE_SURFACE -> {
                String direction = coarseTargetDirection(subject);
                yield russian
                        ? "Я направляюсь к видимому участку " + direction + "."
                        : "I am heading toward a visible patch " + direction + ".";
            }
            case APPROACH_VISIBLE_PLAYER -> russian
                    ? "Я иду к игроку, которого сейчас вижу."
                    : "I am moving toward the player I can currently see.";
            case COLLECT_VISIBLE_ITEM -> russian
                    ? "Я направляюсь к предмету, который сейчас вижу."
                    : "I am heading toward an item I can currently see.";
            case NONE -> russian
                    ? "Пока я никуда конкретно не направляюсь. Я осматриваюсь и выбираю, что исследовать."
                    : "I am not heading anywhere specific. I am looking around and deciding what to explore.";
        };
    }

    private String coarseTargetDirection(PACSubjectEntity subject) {
        if (destinationPoint == null || subject == null) return "перед собой";
        double dx = destinationPoint.x - subject.getX();
        double dz = destinationPoint.z - subject.getZ();
        double yawToTarget = Math.toDegrees(Math.atan2(-dx, dz));
        double relativeYaw = net.minecraft.util.Mth.wrapDegrees(yawToTarget - subject.getYHeadRot());
        if (Math.abs(relativeYaw) < 35.0D) return "впереди";
        if (relativeYaw > 0.0D) return "правее";
        return "левее";
    }

    private void updateIdleAttention(PACSubjectEntity subject, ServerPlayer visiblePlayer) {
        if (visiblePlayer != null) {
            subject.getLookControl().setLookAt(visiblePlayer, 7.0F, 4.0F);
            return;
        }
        if (subject.tickCount < nextLookChangeTick) return;
        float yaw = subject.getYHeadRot() + (subject.getRandom().nextFloat() - 0.5F) * 100.0F;
        float pitch = (subject.getRandom().nextFloat() - 0.35F) * 26.0F;
        Vec3 direction = Vec3.directionFromRotation(pitch, yaw);
        Vec3 lookTarget = subject.getEyePosition().add(direction.scale(6.0D));
        subject.getLookControl().setLookAt(
                lookTarget.x, lookTarget.y, lookTarget.z, 5.0F, 3.0F
        );
        nextLookChangeTick = subject.tickCount + 40 + subject.getRandom().nextInt(60);
    }

    private double distanceToDestinationSquared(PACSubjectEntity subject) {
        if (destination == null) return Double.MAX_VALUE;
        return subject.distanceToSqr(
                destination.getX() + 0.5D, destination.getY(), destination.getZ() + 0.5D
        );
    }

    private static String groundContext(BlockState state) {
        if (state.is(Blocks.GRASS_BLOCK) || state.is(Blocks.DIRT)
                || state.is(Blocks.COARSE_DIRT) || state.is(Blocks.ROOTED_DIRT)
                || state.is(Blocks.MUD)) {
            return "natural_soil";
        }
        if (state.is(Blocks.SAND) || state.is(Blocks.RED_SAND)) return "sand";
        if (state.is(Blocks.GRAVEL)) return "gravel";
        if (state.is(Blocks.STONE) || state.is(Blocks.DEEPSLATE)) return "stone";
        return "other_solid_ground";
    }

    private static double clamp(double value, double min, double max) {
        return Math.max(min, Math.min(max, value));
    }

    private enum Intent {
        NONE,
        EXPLORE_VISIBLE_SURFACE,
        APPROACH_VISIBLE_PLAYER,
        COLLECT_VISIBLE_ITEM
    }

    private record VisibleGround(BlockPos feet, Vec3 point, String context, double campScore) {
        private VisibleGround(BlockPos feet, Vec3 point, String context) {
            this(feet, point, context, 0.0D);
        }
    }

    private record CampResources(
            int water, int wood, int food, int stone, int open,
            int visibleThreats, double score) {
    }

    private record Candidate(VisibleGround ground, PACCausalModel.Prediction prediction,
                             double score) {
    }
}
