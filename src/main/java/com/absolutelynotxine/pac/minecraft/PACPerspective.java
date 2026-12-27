package com.absolutelynotxine.pac.minecraft;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.projectile.ProjectileUtil;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.EntityHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;

import java.util.Optional;
import java.util.function.Predicate;

/**
 * PAC's player-like visual geometry.
 *
 * The 80-degree cone controls what may enter visual perception. The central
 * ray is the virtual crosshair used for direct interactions and placement.
 * This class never places blocks or changes inventories.
 */
public final class PACPerspective {
    public static final double FIELD_OF_VIEW_DEGREES = 80.0D;
    public static final double HALF_FIELD_OF_VIEW_DEGREES = FIELD_OF_VIEW_DEGREES / 2.0D;
    public static final double SURVIVAL_BLOCK_REACH = 4.5D;
    public static final double SURVIVAL_ENTITY_REACH = 3.0D;

    private static final double FOV_COSINE =
            Math.cos(Math.toRadians(HALF_FIELD_OF_VIEW_DEGREES));
    private static final double VECTOR_EPSILON_SQUARED = 1.0E-10D;

    private PACPerspective() {
    }

    /** Spectator entities are outside the subject's perceptual world. */
    public static boolean isPerceptionEligible(boolean spectator) {
        return !spectator;
    }

    public static boolean canPerceiveEntity(Entity observer, Entity target, double maxRange) {
        if (observer == null || target == null || observer == target
                || observer.level() != target.level()
                || !isPerceptionEligible(target.isSpectator())) {
            return false;
        }
        Vec3 targetPoint = target.getBoundingBox().getCenter();
        return isInsideVisualRange(observer, targetPoint, maxRange)
                && hasClearLineOfSight(observer.level(), observer, targetPoint);
    }

    public static boolean isInsideVisualCone(Vec3 lookDirection, Vec3 eyeToTarget) {
        if (lookDirection == null || eyeToTarget == null
                || lookDirection.lengthSqr() < VECTOR_EPSILON_SQUARED
                || eyeToTarget.lengthSqr() < VECTOR_EPSILON_SQUARED) {
            return false;
        }
        return lookDirection.normalize().dot(eyeToTarget.normalize()) >= FOV_COSINE;
    }

    public static boolean isInsideVisualRange(Entity observer, Vec3 target, double maxRange) {
        if (observer == null || target == null || maxRange <= 0.0D) {
            return false;
        }
        Vec3 eyeToTarget = target.subtract(observer.getEyePosition());
        return eyeToTarget.lengthSqr() <= maxRange * maxRange
                && isInsideVisualCone(lookDirection(observer), eyeToTarget);
    }

    /** PAC subjects aim and perceive from their head yaw; other entities use vanilla view rotation. */
    public static Vec3 lookDirection(Entity observer) {
        if (observer instanceof PACSubjectEntity subject) {
            return Vec3.directionFromRotation(subject.getXRot(), subject.getYHeadRot());
        }
        return observer.getViewVector(1.0F);
    }

    public static boolean hasClearLineOfSight(Level level, Entity observer, Vec3 targetPoint) {
        if (level == null || observer == null || targetPoint == null) {
            return false;
        }
        Vec3 eye = observer.getEyePosition();
        BlockHitResult result = level.clip(new ClipContext(
                eye, targetPoint, ClipContext.Block.COLLIDER, ClipContext.Fluid.NONE, observer));
        return result.getType() == HitResult.Type.MISS
                || result.getLocation().distanceToSqr(targetPoint) <= 0.0625D;
    }

    /**
     * Traces the centre reticle against blocks. The returned placement cell is
     * only a candidate; actual BlockItem placement must still use Minecraft's
     * normal placement context and validate inventory, support and collision.
     */
    public static Optional<BlockAim> traceCentralBlockAim(
            Level level,
            Entity observer,
            double blockReach
    ) {
        if (level == null || observer == null || blockReach <= 0.0D) {
            return Optional.empty();
        }

        Vec3 eye = observer.getEyePosition();
        Vec3 direction = lookDirection(observer).normalize();
        if (direction.lengthSqr() < VECTOR_EPSILON_SQUARED) {
            return Optional.empty();
        }

        Vec3 end = eye.add(direction.scale(blockReach));
        BlockHitResult hit = level.clip(new ClipContext(
                eye, end, ClipContext.Block.OUTLINE, ClipContext.Fluid.NONE, observer));

        if (hit.getType() != HitResult.Type.BLOCK) {
            return Optional.empty();
        }

        BlockPos targetBlock = hit.getBlockPos();
        Direction hitFace = hit.getDirection();
        return Optional.of(new BlockAim(
                targetBlock,
                hitFace,
                hit.getLocation(),
                targetBlock.relative(hitFace)
        ));
    }

    /**
     * Traces a direct entity target along the same centre reticle.
     * A block surface closer to the eye than the entity occludes the target.
     */
    public static Optional<EntityAim> traceCentralEntityAim(
            Level level,
            Entity observer,
            double entityReach,
            Predicate<Entity> targetFilter
    ) {
        if (level == null || observer == null || entityReach <= 0.0D || targetFilter == null) {
            return Optional.empty();
        }

        Vec3 eye = observer.getEyePosition();
        Vec3 direction = observer.getViewVector(1.0F).normalize();
        if (direction.lengthSqr() < VECTOR_EPSILON_SQUARED) {
            return Optional.empty();
        }

        Vec3 end = eye.add(direction.scale(entityReach));
        AABB searchArea = observer.getBoundingBox()
                .expandTowards(end.subtract(eye))
                .inflate(1.0D);

        EntityHitResult entityHit = ProjectileUtil.getEntityHitResult(
                level,
                observer,
                eye,
                end,
                searchArea,
                candidate -> candidate != observer && isPerceptionEligible(candidate.isSpectator())
                        && targetFilter.test(candidate)
        );
        if (entityHit == null) {
            return Optional.empty();
        }

        BlockHitResult blockHit = level.clip(new ClipContext(
                eye, end, ClipContext.Block.OUTLINE, ClipContext.Fluid.NONE, observer));
        if (blockHit.getType() == HitResult.Type.BLOCK
                && eye.distanceToSqr(blockHit.getLocation())
                < eye.distanceToSqr(entityHit.getLocation())) {
            return Optional.empty();
        }

        return Optional.of(new EntityAim(entityHit.getEntity(), entityHit.getLocation()));
    }

    public record BlockAim(
            BlockPos targetBlock,
            Direction hitFace,
            Vec3 hitLocation,
            BlockPos placementCell
    ) {
    }

    public record EntityAim(Entity target, Vec3 hitLocation) {
    }
}
