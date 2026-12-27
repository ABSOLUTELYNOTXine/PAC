package com.absolutelynotxine.pac.minecraft;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class LocalSpeechTest {
    @Test
    void nearbyRecipientsCanHearAcrossOpenAirAndIndoors() {
        assertTrue(LocalSpeech.canHear(10.0D * 10.0D, 0, false));
        assertTrue(LocalSpeech.canHear(10.0D * 10.0D, 1, false));
        assertTrue(LocalSpeech.canHear(10.0D * 10.0D, 3, false));
    }

    @Test
    void distanceAndMultipleSolidObstructionsReduceAudibility() {
        double clear = LocalSpeech.audibility(30.0D * 30.0D, 0);
        double oneWall = LocalSpeech.audibility(30.0D * 30.0D, 1);
        double severalWalls = LocalSpeech.audibility(30.0D * 30.0D, 4);

        assertTrue(clear > oneWall);
        assertTrue(oneWall > severalWalls);
        assertFalse(LocalSpeech.canHear(30.0D * 30.0D, 4, false));
        assertFalse(LocalSpeech.canHear(50.0D * 50.0D, 0, false));
    }

    @Test
    void invalidDistanceAndSpectatorsCannotParticipate() {
        assertEquals(0.0D, LocalSpeech.audibility(-1.0D, 0), 1.0e-9);
        assertEquals(0.0D, LocalSpeech.audibility(Double.NaN, 0), 1.0e-9);
        assertFalse(LocalSpeech.canHear(1.0D, 0, true));
        assertTrue(LocalSpeech.canHear(1.0D, 0, false));
    }

    @Test
    void oneOrTwoWallsDoNotSilenceNearbySpeechCompletely() {
        assertTrue(LocalSpeech.canHear(8.0D * 8.0D, 2, false));
    }
}
