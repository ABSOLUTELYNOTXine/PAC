package com.absolutelynotxine.pac.client;

import com.absolutelynotxine.pac.minecraft.PACCraftingMenu;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.screens.inventory.AbstractContainerScreen;
import net.minecraft.network.chat.Component;
import net.minecraft.world.entity.player.Inventory;

/** Minimal, responsive workspace for the subject's 2x2 crafting grid and storage. */
public final class PACCraftingScreen extends AbstractContainerScreen<PACCraftingMenu> {
    public PACCraftingScreen(PACCraftingMenu menu, Inventory playerInventory, Component title) {
        super(menu, playerInventory, title);
        imageWidth = 248;
        imageHeight = 268;
        titleLabelX = 8;
        titleLabelY = 6;
        inventoryLabelX = 8;
        inventoryLabelY = 178;
    }

    @Override
    protected void renderBg(GuiGraphics graphics, float partialTick, int mouseX, int mouseY) {
        int left = leftPos;
        int top = topPos;

        graphics.fill(left, top, left + imageWidth, top + imageHeight, 0xFF252A31);
        graphics.fill(left + 5, top + 5, left + imageWidth - 5, top + imageHeight - 5, 0xFF3A414A);

        // Crafting grid and result.
        drawSlot(graphics, left + 30, top + 24);
        drawSlot(graphics, left + 48, top + 24);
        drawSlot(graphics, left + 30, top + 42);
        drawSlot(graphics, left + 48, top + 42);
        drawSlot(graphics, left + 128, top + 34);

        // Subject main inventory and hotbar.
        for (int row = 0; row < 4; row++) {
            for (int column = 0; column < 9; column++) {
                drawSlot(graphics, left + 8 + column * 18, top + 90 + row * 18);
            }
        }

        // Boots, leggings, chest, helmet and offhand.
        for (int row = 0; row < 5; row++) {
            drawSlot(graphics, left + 196, top + 90 + row * 18);
        }

        // Player inventory.
        for (int row = 0; row < 4; row++) {
            for (int column = 0; column < 9; column++) {
                drawSlot(graphics, left + 8 + column * 18, top + 190 + row * 18);
            }
        }

        graphics.fill(left + 82, top + 31, left + 111, top + 33, 0xFFB3BDC7);
        graphics.fill(left + 105, top + 28, left + 112, top + 36, 0xFFB3BDC7);
    }

    private static void drawSlot(GuiGraphics graphics, int x, int y) {
        graphics.fill(x, y, x + 18, y + 18, 0xFF101419);
        graphics.fill(x + 1, y + 1, x + 17, y + 17, 0xFF747D87);
        graphics.fill(x + 2, y + 2, x + 16, y + 16, 0xFF262C33);
    }

    @Override
    protected void renderLabels(GuiGraphics graphics, int mouseX, int mouseY) {
        graphics.drawString(font, Component.literal("2x2 crafting"), 8, 8, 0xFFFFFF, false);
        graphics.drawString(font, Component.literal("Subject inventory"), 8, 76, 0xFFFFFF, false);
        graphics.drawString(font, Component.literal("Equipment"), 187, 76, 0xFFFFFF, false);
        graphics.drawString(font, Component.literal("Your inventory"), 8, 176, 0xFFFFFF, false);
    }

    @Override
    public void render(GuiGraphics graphics, int mouseX, int mouseY, float partialTick) {
        renderBackground(graphics);
        super.render(graphics, mouseX, mouseY, partialTick);
        renderTooltip(graphics, mouseX, mouseY);
    }
}
