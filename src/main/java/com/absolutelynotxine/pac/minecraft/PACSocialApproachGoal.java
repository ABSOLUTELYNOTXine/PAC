package com.absolutelynotxine.pac.minecraft;

import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.entity.ai.navigation.PathNavigation;
import net.minecraft.world.phys.AABB;

import java.util.EnumSet;

/**
 * A socially motivated approach action. It only chooses players already
 * perceived inside the subject's visual field; it does not seek hidden players.
 */
public final class PACSocialApproachGoal extends Goal {
    private static final double PERCEPTION_RANGE = 24.0D;
    private static final double ARRIVAL_DISTANCE_SQUARED = 9.0D;
    private static final double MIN_SOCIAL_DRIVE = 0.54D;
    private static final double SPEED = 0.78D;
    private static final int MAX_APPROACH_TICKS = 160;

    private final PACSubjectEntity subject;
    private final PathNavigation navigation;
    private ServerPlayer target;
    private int startedAt;
    private int nextEvaluationTick;

    public PACSocialApproachGoal(PACSubjectEntity subject) {
        this.subject = subject;
        this.navigation = subject.getNavigation();
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse() {
        if (!subject.isAlive() || subject.isPassenger() || subject.getTarget() != null
                || !navigation.isDone() || subject.tickCount < nextEvaluationTick
                || subject.mind().motivationSnapshot().socialApproach() < MIN_SOCIAL_DRIVE
                || !(subject.level() instanceof ServerLevel serverLevel)) {
            return false;
        }
        nextEvaluationTick = subject.tickCount + 20;

        ServerPlayer nearest = null;
        double nearestDistance = Double.MAX_VALUE;
        AABB area = subject.getBoundingBox().inflate(PERCEPTION_RANGE);
        for (ServerPlayer player : serverLevel.getEntitiesOfClass(
                ServerPlayer.class, area,
                candidate -> candidate.isAlive() && !candidate.isSpectator())) {
            if (!PACPerspective.canPerceiveEntity(subject, player, PERCEPTION_RANGE)) continue;
            double distance = subject.distanceToSqr(player);
            if (distance <= ARRIVAL_DISTANCE_SQUARED || distance >= nearestDistance) continue;
            nearest = player;
            nearestDistance = distance;
        }

        if (nearest == null) return false;
        var path = navigation.createPath(nearest, 0);
        if (path == null || !path.canReach()) return false;
        target = nearest;
        return true;
    }

    @Override
    public void start() {
        startedAt = subject.tickCount;
        navigation.moveTo(target, SPEED);
    }

    @Override
    public boolean canContinueToUse() {
        return subject.isAlive() && target != null && target.isAlive() && !target.isSpectator()
                && subject.mind().motivationSnapshot().socialApproach() >= MIN_SOCIAL_DRIVE - 0.08D
                && subject.distanceToSqr(target) > ARRIVAL_DISTANCE_SQUARED
                && subject.tickCount - startedAt < MAX_APPROACH_TICKS
                && PACPerspective.canPerceiveEntity(subject, target, PERCEPTION_RANGE);
    }

    @Override
    public void tick() {
        if (target == null) return;
        subject.getLookControl().setLookAt(target, 7.0F, 4.0F);
        if (navigation.isDone() && subject.distanceToSqr(target) > ARRIVAL_DISTANCE_SQUARED) {
            navigation.moveTo(target, SPEED);
        }
    }

    @Override
    public void stop() {
        navigation.stop();
        target = null;
    }
}
