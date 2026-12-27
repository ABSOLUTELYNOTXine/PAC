package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.core.PACCausalModel;
import net.minecraft.core.BlockPos;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.entity.ai.navigation.PathNavigation;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.pathfinder.Path;

import java.util.EnumSet;

/**
 * A small embodied exploration policy. It evaluates reachable destinations
 * using the subject's own action/outcome history, then records what happened.
 * It does not give the subject player-equivalent capabilities.
 */
public final class PACExploreGoal extends Goal {
    private static final int CANDIDATE_COUNT = 12;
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
    private boolean controlTrial;

    public PACExploreGoal(PACSubjectEntity subject) {
        this.subject = subject;
        this.navigation = subject.getNavigation();
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse() {
        if (!subject.isAlive() || subject.isPassenger() || subject.getTarget() != null
                || !navigation.isDone()) {
            return false;
        }
        Candidate best = null;
        for (int index = 0; index < CANDIDATE_COUNT; index++) {
            Candidate candidate = createCandidate();
            if (candidate == null) continue;
            if (best == null || candidate.score > best.score) best = candidate;
        }
        if (best == null) return false;
        destination = best.position;
        context = best.context;
        prediction = best.prediction;
        controlTrial = subject.getRandom().nextInt(CONTROL_TRIAL_ONE_IN) == 0;
        return true;
    }

    private Candidate createCandidate() {
        int dx = subject.getRandom().nextInt(25) - 12;
        int dz = subject.getRandom().nextInt(25) - 12;
        int distanceSquared = dx * dx + dz * dz;
        if (distanceSquared < 36 || distanceSquared > 256) return null;

        BlockPos column = new BlockPos(subject.getBlockX() + dx, 0, subject.getBlockZ() + dz);
        BlockPos feet = subject.level().getHeightmapPos(
                Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, column);
        BlockPos support = feet.below();
        BlockState supportState = subject.level().getBlockState(support);
        if (!supportState.blocksMotion()
                || !subject.level().getBlockState(feet).isAir()
                || !subject.level().getBlockState(feet.above()).isAir()) {
            return null;
        }

        Path path = navigation.createPath(feet, 0);
        if (path == null || !path.canReach() || path.getNodeCount() < 2) return null;

        String candidateContext = groundContext(supportState);
        PACCausalModel.Prediction candidatePrediction =
                subject.mind().predictActionOutcome("walk_to", candidateContext);
        double distancePreference = Math.min(1.0D, Math.sqrt(distanceSquared) / 16.0D);
        double uncertaintyBonus = (1.0D - candidatePrediction.confidence()) * 0.12D;
        double pathPenalty = Math.min(0.18D, path.getNodeCount() * 0.004D);
        double score = candidatePrediction.expectedEffect() * 0.65D
                + uncertaintyBonus + distancePreference * 0.12D
                - pathPenalty + subject.getRandom().nextDouble() * 0.08D;
        return new Candidate(feet, candidateContext, candidatePrediction, score, path);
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
        boolean reached = distanceToDestinationSquared() <= 3.0D;
        double observedEffect;
        if (reached) {
            observedEffect = 1.0D;
        } else if (startingDistance <= 0.001D) {
            observedEffect = -0.25D;
        } else {
            observedEffect = clamp((startingDistance - finalDistance) / startingDistance, -1.0D, 1.0D);
        }

        if (controlTrial) {
            subject.mind().observeControlOutcome(
                    context, observedEffect, subject.level().getGameTime()
            );
        } else {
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

    private record Candidate(BlockPos position, String context,
                             PACCausalModel.Prediction prediction,
                             double score, Path path) {
    }
}
