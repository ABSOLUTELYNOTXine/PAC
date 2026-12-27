package com.absolutelynotxine.pac.minecraft.client;

import com.absolutelynotxine.pac.minecraft.PACSubjectEntity;
import net.minecraft.client.model.PlayerModel;
import net.minecraft.client.model.geom.ModelPart;
import net.minecraft.util.Mth;

/**
 * Player-shaped subject model with a gait driven by actual horizontal motion.
 *
 * Vanilla limb animation remains the default. The velocity fallback keeps
 * Minecraft's MobRenderer path visibly animated when the server-side motor
 * produces small per-tick displacement that vanilla limb interpolation
 * smooths almost completely away.
 */
public final class PACSubjectModel extends PlayerModel<PACSubjectEntity> {
    private static final float WALK_PHASE_PER_TICK = 0.6662F;
    private static final float LEG_SWING = 1.4F;
    private static final float ARM_SWING = 1.0F;
    private static final float SPEED_TO_ANIMATION = 8.0F;

    public PACSubjectModel(ModelPart root, boolean slim) {
        super(root, slim);
    }

    @Override
    public void setupAnim(PACSubjectEntity entity, float limbSwing, float limbSwingAmount,
                          float ageInTicks, float netHeadYaw, float headPitch) {
        super.setupAnim(entity, limbSwing, limbSwingAmount, ageInTicks, netHeadYaw, headPitch);

        float horizontalSpeed = (float) entity.getDeltaMovement().horizontalDistance();
        float velocityDrivenAmount = Mth.clamp(horizontalSpeed * SPEED_TO_ANIMATION, 0.0F, 1.0F);
        float amount = Math.max(Mth.clamp(limbSwingAmount, 0.0F, 1.0F), velocityDrivenAmount);

        if (amount <= 0.005F || entity.isPassenger()) {
            return;
        }

        // limbSwing accumulates with actual travel distance. Using ageInTicks
        // created a fixed-frequency walk cycle even when the subject stopped
        // or changed pace. The real stride now naturally speeds up with sprint.
        float phase = limbSwing * WALK_PHASE_PER_TICK;
        float armSwing = ARM_SWING * (entity.isSprinting() ? 1.15F : 1.0F);
        leftLeg.xRot = Mth.cos(phase + Mth.PI) * LEG_SWING * amount;
        rightLeg.xRot = Mth.cos(phase) * LEG_SWING * amount;
        leftArm.xRot = Mth.cos(phase) * armSwing * amount;
        rightArm.xRot = Mth.cos(phase + Mth.PI) * armSwing * amount;
    }
}
