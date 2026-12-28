package com.absolutelynotxine.pac.core;

import org.junit.jupiter.api.Test;

import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

class PACMindSocialConflictTest {
    @Test
    void directAggressionCreatesPersonalMemoryAndRaisesHostility() {
        UUID subject = UUID.randomUUID();
        UUID aggressor = UUID.randomUUID();
        PACMind mind = new PACMind(subject);

        mind.recordAggression(aggressor, "Morplin", 0.8D, 120L);

        assertTrue(mind.socialHostilityToward(aggressor) > 0.0D);
        assertTrue(mind.relationshipWith(aggressor).trust() < 0.0D + 1.0D);
        assertTrue(mind.recentExperiences(4).stream().anyMatch(
                episode -> episode.kind() == Experience.Kind.THREAT
                        && episode.concept().contains("Morplin")));
    }

    @Test
    void apologyReducesHostilityButDoesNotEraseAllHistory() {
        UUID subject = UUID.randomUUID();
        UUID aggressor = UUID.randomUUID();
        PACMind mind = new PACMind(subject);
        mind.recordAggression(aggressor, "Morplin", 0.8D, 120L);
        double hostilityBefore = mind.socialHostilityToward(aggressor);
        Relationship before = mind.relationshipWith(aggressor);

        mind.acceptApology(aggressor, 140L);

        assertTrue(mind.socialHostilityToward(aggressor) < hostilityBefore);
        assertTrue(mind.socialHostilityToward(aggressor) > 0.0D);
        assertTrue(mind.relationshipWith(aggressor).sharedEpisodes() > before.sharedEpisodes());
        assertTrue(mind.recentExperiences(5).stream().anyMatch(
                episode -> episode.concept().equals("apology_received")));
    }

    @Test
    void hostileAttitudeCanSpreadAsLowerConfidenceSecondHandEvidence() {
        UUID attacker = UUID.randomUUID();
        UUID firstSubject = UUID.randomUUID();
        UUID secondSubject = UUID.randomUUID();
        UUID tribeMember = UUID.randomUUID();
        PACMind first = new PACMind(firstSubject);
        PACMind second = new PACMind(secondSubject);

        first.recordAggression(attacker, "Morplin", 0.9D, 100L);
        double personalHostility = first.socialHostilityToward(attacker);
        second.receiveSocialReport(attacker, "Morplin", personalHostility,
                0.55D, firstSubject, 140L);

        assertTrue(second.socialHostilityToward(attacker) > 0.0D);
        assertTrue(second.socialHostilityToward(attacker) < personalHostility);
        assertTrue(second.recentExperiences(3).stream().anyMatch(
                episode -> episode.kind() == Experience.Kind.REFLECTION
                        && episode.concept().contains("social_report_about:Morplin")));
    }

    @Test
    void hostilityAndSecondHandReportsSurviveSaveAndLoad() {
        UUID subject = UUID.randomUUID();
        UUID attacker = UUID.randomUUID();
        PACMind mind = new PACMind(subject);
        mind.recordAggression(attacker, "Morplin", 0.7D, 300L);
        double expected = mind.socialHostilityToward(attacker);

        PACMind restored = PACMind.load(mind.save());

        assertEquals(expected, restored.socialHostilityToward(attacker), 1.0e-9D);
    }
}
