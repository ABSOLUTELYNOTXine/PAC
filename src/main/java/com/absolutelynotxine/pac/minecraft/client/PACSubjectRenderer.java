package com.absolutelynotxine.pac.minecraft.client;

import com.absolutelynotxine.pac.minecraft.PACSubjectEntity;
import net.minecraft.client.model.PlayerModel;
import net.minecraft.client.model.geom.ModelLayers;
import net.minecraft.client.renderer.entity.EntityRendererProvider;
import net.minecraft.client.renderer.entity.MobRenderer;
import com.mojang.blaze3d.vertex.PoseStack;
import net.minecraft.resources.ResourceLocation;

/** Uses the vanilla wide player model and skin as a temporary demo appearance. */
public final class PACSubjectRenderer extends MobRenderer<PACSubjectEntity, PlayerModel<PACSubjectEntity>> {
    private static final ResourceLocation TEXTURE =
            new ResourceLocation("minecraft", "textures/entity/player/wide/steve.png");

    public PACSubjectRenderer(EntityRendererProvider.Context context) {
        super(context, new PlayerModel<>(context.bakeLayer(ModelLayers.PLAYER), false), 0.5F);
    }

    /** Vanilla PlayerRenderer applies this scale; MobRenderer does not. */
    @Override
    protected void scale(PACSubjectEntity entity, PoseStack poseStack, float partialTick) {
        poseStack.scale(0.9375F, 0.9375F, 0.9375F);
    }

    @Override
    public ResourceLocation getTextureLocation(PACSubjectEntity entity) {
        return TEXTURE;
    }
}
