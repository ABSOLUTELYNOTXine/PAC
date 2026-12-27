package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACDeathTransferPolicyTest {
    @Test
    void transfersOnlyOnTheFirstLethalHitOutsideLimbo() {
        assertTrue(PACDeathTransferPolicy.shouldTransfer(true, false, false, 20.0F, 20.0F));
        assertTrue(PACDeathTransferPolicy.shouldTransfer(true, false, false, 4.0F, 8.0F));
    }

    @Test
    void ignoresNonPacTerminalAndLimboEntities() {
        assertFalse(PACDeathTransferPolicy.shouldTransfer(false, false, false, 20.0F, 20.0F));
        assertFalse(PACDeathTransferPolicy.shouldTransfer(true, true, false, 20.0F, 20.0F));
        assertFalse(PACDeathTransferPolicy.shouldTransfer(true, false, true, 20.0F, 20.0F));
    }

    @Test
    void nonLethalAndInvalidDamageNeverTriggerTransfer() {
        assertFalse(PACDeathTransferPolicy.shouldTransfer(true, false, false, 20.0F, 19.99F));
        assertFalse(PACDeathTransferPolicy.shouldTransfer(true, false, false, 20.0F, 0.0F));
        assertFalse(PACDeathTransferPolicy.shouldTransfer(true, false, false, 0.0F, 20.0F));
        assertFalse(PACDeathTransferPolicy.shouldTransfer(true, false, false, Float.NaN, 20.0F));
        assertFalse(PACDeathTransferPolicy.shouldTransfer(true, false, false, 20.0F, Float.POSITIVE_INFINITY));
    }
}
