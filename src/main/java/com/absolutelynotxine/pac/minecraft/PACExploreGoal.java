package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.core.PACCausalModel;
import net.minecraft.core.BlockPos;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.entity.ai.navigation.PathNavigation;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;

import java.util.ArrayList;
import java.util.EnumSet;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * First bounded exploration policy for one embodied PAC subject.
 *
 * Candidate ground positions are sampled only along clear rays inside the
 * subject's visual cone. Minecraft navigation is used only after a visible
 * destination has been selected, as a locomotion/collision service.
 */
public final class PACExploreGoal extends Goal {
    private static final double[] HORIZONTAL_OFFSETS = {-36.0D, -18.0D, 0.0D, 18.0D, 36.0D};
    private static final float[] DOWNWARD_PITCHES = {8.0F, 18.0F, 28.0F};
    private static final double[] SAMPLE_DISTANCES = {4.0D, 7.5D, 11.0D};
    private static final double VISUAL_RANGE = 12.0D;
    private static final int MAX_PATH_CANDIDATES = 10;
    private static final int EVALUATION_INTERVAL_TICKS = 20;
    private static final int MAX_TRAVEL_TICKS = 220;
    private static final int CONTROL_TRIAL_TICKS = 40;
    private static final int CONTROL_TRIAL_ONE_IN = 8;
    private static final double SPEED = 0.72D;

    private final PACSubjectEntity subject;
    private final PathNavigation navigation;
    private BlockPos destination;
    private String context;
    private PACCausalModel.Prediction prediction;
    private double startingDistance;
    private int startedAt;
    private int nextEvaluationTick;
    private boolean controlTrial;

    public PACExploreGoal(PACSubjectEntity subject) {
        this.subject = subject;
        this.navigation = subject.getNavigation();
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse() {
        if (!subject.isAlive() || subject.isPassenger() || subject.getTarget() != null
                || !navigation.isDone() || subject.tickCount < nextEvaluationTick) {
            return false;
        }
        nextEvaluationTick = subject.tickCount + EVALUATION_INTERVAL_TICKS;

        Candidate best = null;
        List<BlockPos> visibleGround = visibleGroundCandidates();
        double curiosity = subject.mind().motivationSnapshot().curiosity();
        int candidateLimit = Math.min(visibleGround.size(), MAX_PATH_CANDIDATES);
        for (int index = 0; index < candidateLimit; index++) {
            Candidate candidate = evaluateCandidate(visibleGround.get(index), curiosity);
            if (candidate != null && (best == null || candidate.score > best.score)) {
                best = candidate;
            }
        }
        if (best == null) return false;

        destination = best.position;
        context = best.context;
        prediction = best.prediction;
        controlTrial = subject.getRandom().nextInt(CONTROL_TRIAL_ONE_IN) == 0;
        return true;
    }

    /**
     * Samples only ground positions lying on clear visual rays. This prevents
     * random heightmap queries from becoming an unseen-world target oracle.
     */
    private List<BlockPos> visibleGroundCandidates() {
        Vec3 eye = subject.getEyePosition();
        Set<BlockPos> candidates = new HashSet<>();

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
                    Vec3 groundScanEnd = sample.add(0.0D, -VISUAL_RANGE, 0.0D);
                    BlockHitResult groundHit = subject.level().clip(new ClipContext(
                            sample, groundScanEnd, ClipContext.Block.COLLIDER,
                            ClipContext.Fluid.NONE, subject
                    ));
                    if (groundHit.getType() != HitResult.Type.BLOCK
                            || groundHit.getDirection() != net.minecraft.core.Direction.UP) {
                        continue;
                    }
                    BlockPos feet = groundHit.getBlockPos().above();
                    Vec3 targetPoint = new Vec3(
                            feet.getX() + 0.5D, feet.getY() + 0.05D, feet.getZ() + 0.5D
                    );

                    if (!PACPerspective.isInsideVisualRange(subject, targetPoint, VISUAL_RANGE)
                            || !PACPerspective.hasClearLineOfSight(subject.level(), subject, targetPoint)) {
                        continue;
                    }
                    if (subject.distanceToSqr(targetPoint) < 12.25D
                            || subject.distanceToSqr(targetPoint) > VISUAL_RANGE * VISUAL_RANGE) {
                        continue;
                    }

                    BlockPos support = feet.below();
                    BlockState supportState = subject.level().getBlockState(support);
                    if (!supportState.blocksMotion()
                            || !subject.level().getFluidState(feet).isEmpty()
                            || !subject.level().getFluidState(feet.above()).isEmpty()
                            || !subject.level().getBlockState(feet).isAir()
                            || !subject.level().getBlockState(feet.above()).isAir()) {
                        continue;
                    }
                    subject.rememberVisibleSurface(support, groundContext(supportState));
                    candidates.add(feet.immutable());
                }
            }
        }

        List<BlockPos> shuffled = new ArrayList<>(candidates);
        // Randomize path-query order so the first few candidates are not always
        // biased toward the leftmost ray in the field of view.
        for (int index = shuffled.size() - 1; index > 0; index--) {
            int swap = subject.getRandom().nextInt(index + 1);
            BlockPos item = shuffled.get(index);
            shuffled.set(index, shuffled.get(swap));
            shuffled.set(swap, item);
        }
        return shuffled;
    }

    private Candidate evaluateCandidate(BlockPos feet, double curiosity) {
        BlockState supportState = subject.level().getBlockState(feet.below());
        var path = navigation.createPath(feet, 0);
        if (path == null || !path.canReach() || path.getNodeCount() < 2) return null;

        // The pathfinder only answers whether the body can reach this already
        // visible point. Its hidden route details are not written to the mind.
        String candidateContext = groundContext(supportState);
        PACCausalModel.Prediction candidatePrediction =
                subject.mind().predictActionOutcome("walk_to", candidateContext);
        double distance = Math.sqrt(subject.distanceToSqr(
                feet.getX() + 0.5D, feet.getY(), feet.getZ() + 0.5D
        ));
        double distancePreference = Math.min(1.0D, distance / VISUAL_RANGE);
        double uncertaintyBonus = (1.0D - candidatePrediction.confidence()) * 0.12D;
        double score = candidatePrediction.expectedEffect() * 0.65D
                + uncertaintyBonus * curiosity + distancePreference * 0.10D
                + subject.getRandom().nextDouble() * 0.06D;
        return new Candidate(feet, candidateContext, candidatePrediction, score);
    }

    @Override
    public void start() {
        startedAt = subject.tickCount;
        startingDistance = distanceToDestination();
        if (controlTrial) {
            navigation.stop();
        } else {
            navigation.moveTo(destination.getX() + 0.5D, destination.getY(),
                    destination.getZ() + 0.5D, SPEED);
        }
    }

    @Override
    public boolean canContinueToUse() {
        if (!subject.isAlive()) return false;
        if (controlTrial) {
            return subject.tickCount - startedAt < CONTROL_TRIAL_TICKS;
        }
        return !navigation.isDone()
                && distanceToDestinationSquared() > 3.0D
                && subject.tickCount - startedAt < MAX_TRAVEL_TICKS;
    }

    @Override
    public void stop() {
        if (destination == null || context == null || prediction == null) {
            navigation.stop();
            return;
        }

        double finalDistance = distanceToDestination();
        double observedEffect;
        if (controlTrial) {
            observedEffect = startingDistance <= 0.001D ? 0.0D
                    : clamp((startingDistance - finalDistance) / startingDistance, -1.0D, 1.0D);
            subject.mind().observeControlOutcome(
                    context, observedEffect, subject.level().getGameTime()
            );
        } else {
            boolean reached = distanceToDestinationSquared() <= 3.0D;
            if (reached) {
                observedEffect = 1.0D;
            } else if (startingDistance <= 0.001D) {
                observedEffect = -0.25D;
            } else {
                observedEffect = clamp(
                        (startingDistance - finalDistance) / startingDistance, -1.0D, 1.0D
                );
            }
            subject.mind().observeActionOutcome(
                    "walk_to", context, prediction.expectedEffect(), observedEffect,
                    subject.level().getGameTime()
            );
        }

        navigation.stop();
        destination = null;
        context = null;
        prediction = null;
        controlTrial = false;
    }

    private double distanceToDestination() {
        return Math.sqrt(distanceToDestinationSquared());
    }

    private double distanceToDestinationSquared() {
        if (destination == null) return Double.MAX_VALUE;
        return subject.distanceToSqr(destination.getX() + 0.5D,
                destination.getY(), destination.getZ() + 0.5D);
    }

    static String groundContext(BlockState state) {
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

    private record Candidate(BlockPos position, String context,
                             PACCausalModel.Prediction prediction, double score) {
    }
}
