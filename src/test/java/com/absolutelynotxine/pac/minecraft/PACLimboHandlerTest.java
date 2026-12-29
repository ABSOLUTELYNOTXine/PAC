package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACLimboHandlerTest {
    @Test
    void everyPacSubjectInLimboMustBeProtected() {
        assertTrue(PACLimboHandler.shouldProtectSubject(true, true));
        assertFalse(PACLimboHandler.shouldProtectSubject(false, true));
        assertFalse(PACLimboHandler.shouldProtectSubject(true, false));
        assertFalse(PACLimboHandler.shouldProtectSubject(false, false));
    }
}
