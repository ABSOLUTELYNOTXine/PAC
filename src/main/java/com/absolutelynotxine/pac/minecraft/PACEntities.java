package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.PACMod;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.MobCategory;
import net.minecraftforge.event.entity.EntityAttributeCreationEvent;
import net.minecraftforge.eventbus.api.IEventBus;
import net.minecraftforge.registries.DeferredRegister;
import net.minecraftforge.registries.ForgeRegistries;
import net.minecraftforge.registries.RegistryObject;

/** Registry for actual PAC world subjects. */
public final class PACEntities {
    public static final DeferredRegister<EntityType<?>> ENTITY_TYPES =
            DeferredRegister.create(ForgeRegistries.ENTITY_TYPES, PACMod.MOD_ID);

    public static final RegistryObject<EntityType<PACSubjectEntity>> SUBJECT =
            ENTITY_TYPES.register("subject", () -> EntityType.Builder
                    .<PACSubjectEntity>of(PACSubjectEntity::new, MobCategory.CREATURE)
                    .sized(0.6F, 1.8F)
                    .clientTrackingRange(10)
                    .updateInterval(3)
                    .build(PACMod.MOD_ID + ":subject"));

    private PACEntities() {
    }

    public static void registerAttributes(EntityAttributeCreationEvent event) {
        event.put(SUBJECT.get(), PACSubjectEntity.createAttributes().build());
    }
}
