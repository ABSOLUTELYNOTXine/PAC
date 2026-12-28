package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.communication.SpeechAct;
import com.absolutelynotxine.pac.communication.SpeechMessage;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.phys.AABB;

import java.util.UUID;

/**
 * Per-subject, memory-backed de-escalation and self-defence.
 * A single accidental hit produces a warning; repeated aggression is answered
 * only while the aggressor remains directly visible and within reach.
 */
public final class PACConflictController {
    private static final long INCIDENT_WINDOW_TICKS = 240L;
    private static final long GRUDGE_WINDOW_TICKS = 1_200L;
    private static final long STRIKE_INTERVAL_TICKS = 20L;
    private static final double NOTICE_RANGE = 12.0D;
    private static final double STRIKE_RANGE_SQUARED = 9.0D;

    private UUID aggressorId;
    private int attacks;
    private long lastAttackTick = Long.MIN_VALUE;
    private long nextStrikeTick;
    private long nextWarningTick;

    public void observeAttack(PACSubjectEntity subject, LivingEntity attacker,
                              double damage, long now) {
        if (subject == null || attacker == null || attacker == subject
                || !attacker.isAlive() || attacker.level() != subject.level()) return;

        if (!attacker.getUUID().equals(aggressorId)
                || lastAttackTick == Long.MIN_VALUE
                || now < lastAttackTick
                || now - lastAttackTick > INCIDENT_WINDOW_TICKS) {
            aggressorId = attacker.getUUID();
            attacks = 0;
            nextStrikeTick = now;
        }
        attacks = Math.min(8, attacks + 1);
        lastAttackTick = now;
        subject.mind().recordAggression(attacker.getUUID(),
                attacker.getDisplayName().getString(), Math.min(1.0D, Math.max(0.15D, damage / 6.0D)), now);
        warn(subject, attacker, now);
    }

    /** Returns true while a visible confrontation owns the subject's motor. */
    public boolean tick(PACSubjectEntity subject, ServerLevel level) {
        if (subject == null || level == null || aggressorId == null) return false;
        long now = level.getGameTime();
        if (lastAttackTick == Long.MIN_VALUE || now < lastAttackTick
                || now - lastAttackTick > GRUDGE_WINDOW_TICKS) {
            clearActiveConfrontation();
            return false;
        }

        Entity entity = level.getEntity(aggressorId);
        if (!(entity instanceof LivingEntity aggressor)
                || !aggressor.isAlive() || aggressor.level() != level) {
            return false;
        }

        double distanceSquared = subject.distanceToSqr(aggressor);
        if (distanceSquared > NOTICE_RANGE * NOTICE_RANGE
                || !PACPerspective.hasClearLineOfSight(level, subject, aggressor.getEyePosition())) {
            // The subject remembers who attacked, but never pursues an unseen target.
            subject.stopPlayerMovement();
            return false;
        }

        subject.getLookControl().setLookAt(aggressor, 9.0F, 7.0F);
        if (attacks < 2) {
            subject.stopPlayerMovement();
            return true;
        }

        if (distanceSquared <= STRIKE_RANGE_SQUARED) {
            subject.stopPlayerMovement();
            if (now >= nextStrikeTick) {
                subject.doHurtTarget(aggressor);
                nextStrikeTick = now + STRIKE_INTERVAL_TICKS;
            }
            return true;
        }

        subject.moveWithPlayerPace(
                aggressor.getX(), aggressor.getY(), aggressor.getZ(), false);
        return true;
    }

    /** An apology from the same audible speaker cancels the active escalation. */
    public boolean acceptApology(PACSubjectEntity subject, UUID speakerId, long now) {
        if (subject == null || speakerId == null || !speakerId.equals(aggressorId)
                || lastAttackTick == Long.MIN_VALUE || now < lastAttackTick
                || now - lastAttackTick > GRUDGE_WINDOW_TICKS) {
            return false;
        }
        subject.mind().acceptApology(speakerId, now);
        clearActiveConfrontation();
        subject.stopPlayerMovement();
        return true;
    }

    private void warn(PACSubjectEntity subject, LivingEntity attacker, long now) {
        if (now < nextWarningTick) return;
        String line = attacks == 1
                ? "Stop. I don't want to fight. Don't hit me again."
                : "I warned you. Back off and leave me alone.";
        SpeechMessage warning = SpeechMessage.create(
                subject.getUUID(), subject.getDisplayName().getString(),
                attacker.getUUID(), SpeechAct.WARNING, line, now);
        if (subject.level() instanceof ServerLevel level) {
            PACSpeechNetwork.speak(level, subject, subject.mind(), warning);
        }
        nextWarningTick = now + 40L;
    }

    private void clearActiveConfrontation() {
        aggressorId = null;
        attacks = 0;
        lastAttackTick = Long.MIN_VALUE;
        nextStrikeTick = 0L;
        nextWarningTick = 0L;
    }

    public CompoundTag save() {
        CompoundTag tag = new CompoundTag();
        if (aggressorId != null) tag.putUUID("aggressor", aggressorId);
        tag.putInt("attacks", attacks);
        tag.putLong("lastAttackTick", lastAttackTick);
        tag.putLong("nextStrikeTick", nextStrikeTick);
        tag.putLong("nextWarningTick", nextWarningTick);
        return tag;
    }

    public void load(CompoundTag tag) {
        clearActiveConfrontation();
        if (tag == null || !tag.hasUUID("aggressor")) return;
        aggressorId = tag.getUUID("aggressor");
        attacks = Math.max(0, Math.min(8, tag.getInt("attacks")));
        lastAttackTick = tag.getLong("lastAttackTick");
        nextStrikeTick = Math.max(0L, tag.getLong("nextStrikeTick"));
        nextWarningTick = Math.max(0L, tag.getLong("nextWarningTick"));
    }
}
