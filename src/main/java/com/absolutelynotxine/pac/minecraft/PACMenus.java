package com.absolutelynotxine.pac.minecraft;

import com.absolutelynotxine.pac.PACMod;
import net.minecraft.world.inventory.MenuType;
import net.minecraftforge.common.extensions.IForgeMenuType;
import net.minecraftforge.registries.DeferredRegister;
import net.minecraftforge.registries.ForgeRegistries;
import net.minecraftforge.registries.RegistryObject;

/** Registered server/client menu types for PAC subject workspaces. */
public final class PACMenus {
    public static final DeferredRegister<MenuType<?>> MENUS =
            DeferredRegister.create(ForgeRegistries.MENU_TYPES, PACMod.MOD_ID);

    public static final RegistryObject<MenuType<PACCraftingMenu>> SUBJECT_CRAFTING =
            MENUS.register("subject_crafting", () -> IForgeMenuType.create(PACCraftingMenu::new));

    private PACMenus() {
    }
}
