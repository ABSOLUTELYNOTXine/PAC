package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PACSocialContactTest {
    @Test
    void speechRequiresARealFaceToFaceContact() {
        assertTrue(PACSocialContact.canSpeak(4.0D, 0.9D, true));
        assertFalse(PACSocialContact.canSpeak(25.0D, 0.9D, true));
        assertFalse(PACSocialContact.canSpeak(4.0D, 0.1D, true));
        assertFalse(PACSocialContact.canSpeak(4.0D, 0.9D, false));
    }

    @Test
    void invalidOrNegativeDistancesCannotBecomeContact() {
        assertFalse(PACSocialContact.inRange(Double.NaN));
        assertFalse(PACSocialContact.inRange(Double.POSITIVE_INFINITY));
        assertFalse(PACSocialContact.inRange(-0.1D));
    }
}
