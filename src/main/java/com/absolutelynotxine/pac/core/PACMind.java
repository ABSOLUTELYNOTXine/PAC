package com.absolutelynotxine.pac.core;

import java.util.List;
import java.util.Objects;
import java.util.UUID;

/**
 * Persistent individual cognitive substrate.
 * No Goal objects, job queue, role, preset personality profile or
 * natural-language inner monologue live in this core.
 */
public final class PACMind {
    private final UUID subjectId;
    private final PACMemory memory;
    private final SocialModel socialModel;
    private final GlobalWorkspace workspace;
    private AffectState affect;
    private boolean alive = true;

    public PACMind(UUID subjectId) {
        this(subjectId, new PACMemory(), new SocialModel(), new GlobalWorkspace(), AffectState.neutral());
    }

    PACMind(UUID subjectId, PACMemory memory, SocialModel socialModel,
            GlobalWorkspace workspace, AffectState initialAffect) {
        this.subjectId = Objects.requireNonNull(subjectId, "subjectId");
        this.memory = Objects.requireNonNull(memory, "memory");
        this.socialModel = Objects.requireNonNull(socialModel, "socialModel");
        this.workspace = Objects.requireNonNull(workspace, "workspace");
        this.affect = Objects.requireNonNull(initialAffect, "initialAffect");
    }

    public synchronized void experience(Experience experience) {
        if (!alive) return;
        memory.remember(experience);

        if (experience.kind() == Experience.Kind.SOCIAL_INTERACTION
                && experience.relatedSubject() != null) {
            double warmth = experience.evidence("warmth", 0.5);
            double reliability = experience.evidence("reliability", 0.5);
            socialModel.observeInteraction(experience.relatedSubject(), warmth, reliability,
                    experience.occurredAt());
            affect = affect.afterSupportiveContact((warmth + reliability) / 2.0);
        } else if (experience.kind() == Experience.Kind.SOCIAL_LOSS
                && experience.relatedSubject() != null) {
            UUID lostSubject = experience.relatedSubject();
            Relationship relationship = socialModel.relationshipWith(lostSubject);
            double history = Math.min(1.0, memory.countRelated(lostSubject) / 20.0);
            socialModel.markDeceased(lostSubject);
            affect = affect.afterSocialLoss(relationship.bond(), relationship.familiarity(), history);
        } else if (experience.kind() == Experience.Kind.MEMORY_CUE
                && experience.relatedSubject() != null) {
            affect = affect.afterReminder(experience.evidence("relevance", 0.5));
        }

        workspace.admit(experience.concept(), experience.kind(),
                salience(experience), experience.occurredAt());
    }

    public synchronized void advance(double elapsedSeconds) {
        if (!alive) return;
        affect = affect.advance(elapsedSeconds);
        workspace.advance(elapsedSeconds);
    }

    public synchronized MindSnapshot snapshot() {
        return new MindSnapshot(subjectId, alive, affect, memory.size(),
                socialModel.knownRelationshipCount(), socialModel.livingKnownRelationshipCount(),
                workspace.snapshot());
    }

    public synchronized void markDeceased() {
        alive = false;
    }

    public UUID subjectId() { return subjectId; }

    private double salience(Experience experience) {
        double novelty = experience.evidence("novelty", 0.0);
        double urgency = experience.evidence("urgency", 0.0);
        double personalRelevance = experience.evidence("personal_relevance", 0.25);
        double affectiveWeight = Math.abs(affect.valence()) * 0.15
                + affect.arousal() * 0.10 + affect.griefLoad() * 0.10;
        return clamp(0.25 * personalRelevance + 0.35 * novelty + 0.30 * urgency + affectiveWeight);
    }

    private static double clamp(double value) {
        return Math.max(0.0, Math.min(1.0, value));
    }

    public record MindSnapshot(UUID subjectId, boolean alive, AffectState affect,
                               int autobiographicalEpisodeCount, int knownRelationships,
                               int livingKnownRelationships, List<WorkspaceEntry> attendedContents) {
        public MindSnapshot { attendedContents = List.copyOf(attendedContents); }
    }
}
