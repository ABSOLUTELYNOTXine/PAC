package com.absolutelynotxine.pac.core;

import org.junit.jupiter.api.Test;

import java.util.Map;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

class PACMindMotivationTest {
    @Test
    void neutralSubjectHasEnoughSocialDriveToApproachAVisiblePlayer() {
        PACMind mind = new PACMind(UUID.randomUUID());
        assertTrue(mind.motivationSnapshot().socialApproach() >= 0.54D);
    }

    @Test
    void newUnexpectedExperienceRaisesCuriosityDrive() {
        PACMind mind = new PACMind(UUID.randomUUID());
        double before = mind.motivationSnapshot().curiosity();

        mind.experience(new Experience(
                100L, Experience.Kind.PERCEPTION, "unfamiliar_visual_pattern",
                null, Map.of("novelty", 1.0D, "personal_relevance", 0.8D)
        ));

        PACMind.MotivationSnapshot after = mind.motivationSnapshot();
        assertTrue(after.curiosity() > before);
        assertEquals("unfamiliar_visual_pattern", after.attendedConcept());
    }

    @Test
    void individualSocialLossRaisesSocialApproachDrive() {
        PACMind mind = new PACMind(UUID.randomUUID());
        UUID contact = UUID.randomUUID();
        mind.experience(new Experience(
                100L, Experience.Kind.SOCIAL_OBSERVATION, "met_contact",
                contact, Map.of("familiarity", 0.9D, "novelty", 0.5D)
        ));
        double beforeLoss = mind.motivationSnapshot().socialApproach();

        mind.experience(new Experience(
                200L, Experience.Kind.SOCIAL_LOSS, "contact_lost",
                contact, Map.of()
        ));

        assertTrue(mind.motivationSnapshot().socialApproach() > beforeLoss);
    }

    @Test
    void supportiveContactReducesLaterSocialApproachDrive() {
        PACMind mind = new PACMind(UUID.randomUUID());
        UUID contact = UUID.randomUUID();
        mind.experience(new Experience(
                100L, Experience.Kind.SOCIAL_OBSERVATION, "met_contact",
                contact, Map.of("familiarity", 0.7D)
        ));
        double before = mind.motivationSnapshot().socialApproach();

        mind.experience(new Experience(
                200L, Experience.Kind.SOCIAL_INTERACTION, "supportive_contact",
                contact, Map.of("warmth", 1.0D, "reliability", 1.0D)
        ));

        assertTrue(mind.motivationSnapshot().socialApproach() < before);
    }
}
