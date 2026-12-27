package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class LocalSpeechTest {
    @Test
    void recipientsMustBeNearbyAndInOpenAir() {
        assertTrue(LocalSpeech.canHear(50.0 * 50.0, true));
        assertFalse(LocalSpeech.canHear(50.01 * 50.01, true));
        assertFalse(LocalSpeech.canHear(10.0 * 10.0, false));
        assertFalse(LocalSpeech.canHear(-1.0, true));
    }

    @Test
    void spectatorIsNeverAnAudibleParticipant() {
        assertFalse(LocalSpeech.canHear(1.0, true, true));
        assertFalse(LocalSpeech.canHear(50.0 * 50.0, true, true));
        assertTrue(LocalSpeech.canHear(1.0, true, false));
    }
}
