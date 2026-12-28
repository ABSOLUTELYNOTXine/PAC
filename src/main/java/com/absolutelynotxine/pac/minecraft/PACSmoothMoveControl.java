package com.absolutelynotxine.pac.minecraft;

import net.minecraft.util.Mth;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.ai.control.MoveControl;

/**
 * Player-like body turning for PAC subjects.
 *
 * Vanilla MoveControl can rotate a mob's body through a large angle in one
 * tick. This controller retains its normal collision-aware acceleration and
 * steering, but caps the body-yaw change so the head can lead the turn and the
 * body follows without snapping.
 */
public final class PACSmoothMoveControl extends MoveControl {
    public static final float MAX_BODY_YAW_CHANGE_PER_TICK = 12.0F;

    public PACSmoothMoveControl(Mob mob) {
        super(mob);
    }

    @Override
    public void tick() {
        float previousYaw = mob.getYRot();
        super.tick();

        float requestedYaw = mob.getYRot();
        float limitedYaw = previousYaw
                + limitYawDelta(Mth.wrapDegrees(requestedYaw - previousYaw));
        mob.setYRot(limitedYaw);
        mob.setYBodyRot(limitedYaw);
    }

    static float limitYawDelta(float delta) {
        if (!Float.isFinite(delta)) return 0.0F;
        return Mth.clamp(
                Mth.wrapDegrees(delta),
                -MAX_BODY_YAW_CHANGE_PER_TICK,
                MAX_BODY_YAW_CHANGE_PER_TICK
        );
    }
}
