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

    @Test
    void openIntentionsAreReintroducedIntoAttentionAfterWorkspaceDecay() {
        PACMind mind = new PACMind(UUID.randomUUID());
        mind.experience(new Experience(
                1L,
                Experience.Kind.REFLECTION,
                "unimplemented_intent_proposal:move closer to the river",
                UUID.randomUUID(),
                Map.of(
                        "personal_relevance", 0.75D,
                        "novelty", 0.85D,
                        "proposal_only", 1.0D,
                        "executed", 0.0D
                )
        ));

        mind.advance(0.05D, 10L);
        String expectedFocus =
                "cognitive_goal:consider_proposed_intention:move closer to the river";
        assertTrue(mind.snapshot().attendedContents().stream()
                .anyMatch(entry -> entry.concept().equals(expectedFocus)));
        assertEquals(expectedFocus, mind.motivationSnapshot().attendedConcept());

        // The workspace is allowed to decay, but an unresolved personal goal
        // is periodically admitted again while the subject's internal clock runs.
        mind.advance(120.0D, 2410L);
        assertTrue(mind.snapshot().attendedContents().stream()
                .anyMatch(entry -> entry.concept().equals(expectedFocus)));

        assertTrue(mind.reasoningCore().abandonProposedIntention(
                "move closer to the river", "The subject chose another priority.", 2420L));
        mind.advance(120.0D, 4810L);
        assertFalse(mind.snapshot().attendedContents().stream()
                .anyMatch(entry -> entry.concept().equals(expectedFocus)));
    }

    @Test
    void adoptedIntentionsReceiveMoreAttentionThanUnadoptedProposals() {
        PACMind considered = new PACMind(UUID.randomUUID());
        PACMind adopted = new PACMind(UUID.randomUUID());
        UUID context = UUID.randomUUID();

        considered.experience(new Experience(
                1L, Experience.Kind.REFLECTION,
                "unimplemented_intent_proposal:warn Flint about the cave",
                context,
                Map.of("personal_relevance", 0.75D, "proposal_only", 1.0D, "executed", 0.0D)
        ));
        adopted.experience(new Experience(
                1L, Experience.Kind.REFLECTION,
                "unimplemented_intent_proposal:warn Flint about the cave",
                context,
                Map.of("personal_relevance", 0.75D, "proposal_only", 1.0D, "executed", 0.0D)
        ));
        assertTrue(adopted.reasoningCore().adoptProposedIntention(
                "warn Flint about the cave", "The subject decided to retain this goal.", 2L));

        considered.advance(0.05D, 10L);
        adopted.advance(0.05D, 10L);

        String key = "cognitive_goal:consider_proposed_intention:warn Flint about the cave";
        double consideredActivation = considered.snapshot().attendedContents().stream()
                .filter(entry -> entry.concept().equals(key))
                .mapToDouble(WorkspaceEntry::activation)
                .findFirst().orElseThrow();
        double adoptedActivation = adopted.snapshot().attendedContents().stream()
                .filter(entry -> entry.concept().equals(key))
                .mapToDouble(WorkspaceEntry::activation)
                .findFirst().orElseThrow();

        assertTrue(adoptedActivation > consideredActivation);
    }
}
