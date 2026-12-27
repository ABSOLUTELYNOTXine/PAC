package com.absolutelynotxine.pac.core;

import com.absolutelynotxine.pac.communication.SpeechMessage;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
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
    private long cognitiveClockMillis;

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

    /** Converts a heard utterance into this subject's own remembered experience. */
    public synchronized void hear(SpeechMessage message) {
        if (message == null || !alive) return;
        double personalRelevance = message.isAddressedTo(subjectId) ? 0.9 : 0.4;
        double urgency = switch (message.act()) {
            case WARNING -> 0.85;
            case REQUEST -> 0.55;
            case QUESTION -> 0.40;
            default -> 0.20;
        };
        if (!message.speakerId().equals(subjectId)) {
            socialModel.observePresence(message.speakerId(), 0.2, message.createdAt());
        }
        experience(new Experience(
                message.createdAt(),
                Experience.Kind.COMMUNICATION,
                message.act().name() + " from " + message.speakerName() + ": " + message.content(),
                message.speakerId(),
                Map.of("personal_relevance", personalRelevance, "urgency", urgency, "novelty", 0.2)
        ));
    }

    public synchronized List<Experience> recentExperiences(int limit) {
        return memory.recent(limit);
    }

    public synchronized void experience(Experience experience) {
        if (!alive) return;
        cognitiveClockMillis = Math.max(cognitiveClockMillis, experience.occurredAt());
        memory.remember(experience);

        if (experience.kind() == Experience.Kind.SOCIAL_INTERACTION
                && experience.relatedSubject() != null) {
            double warmth = experience.evidence("warmth", 0.5);
            double reliability = experience.evidence("reliability", 0.5);
            socialModel.observeInteraction(experience.relatedSubject(), warmth, reliability,
                    experience.occurredAt());
            affect = affect.afterSupportiveContact((warmth + reliability) / 2.0);
        } else if (experience.kind() == Experience.Kind.SOCIAL_OBSERVATION
                && experience.relatedSubject() != null) {
            double familiarity = experience.evidence("familiarity", 0.25);
            socialModel.observePresence(experience.relatedSubject(), familiarity, experience.occurredAt());
            affect = affect.afterSocialPresence(familiarity);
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
        if (!alive || elapsedSeconds <= 0.0) return;
        affect = affect.advance(elapsedSeconds);
        workspace.advance(elapsedSeconds);
        cognitiveClockMillis += Math.round(elapsedSeconds * 1000.0);

        // This is an internal relevance signal, not a command or a goal object.
        double socialPressure = 1.0 - affect.socialBelonging();
        if (socialPressure > 0.45) {
            workspace.admit("social_connection_tension", Experience.Kind.SOCIAL_OBSERVATION,
                    clamp((socialPressure - 0.35) * 0.55), cognitiveClockMillis);
        }
    }

    public synchronized MindSnapshot snapshot() {
        return new MindSnapshot(subjectId, alive, affect, memory.size(),
                socialModel.knownRelationshipCount(), socialModel.livingKnownRelationshipCount(),
                workspace.snapshot());
    }

    public synchronized void markDeceased() { alive = false; }

    public UUID subjectId() { return subjectId; }

    /** Serializes the individual's own continuing state into Minecraft NBT. */
    public synchronized CompoundTag save() {
        CompoundTag root = new CompoundTag();
        root.putUUID("subjectId", subjectId);
        root.putBoolean("alive", alive);
        root.putLong("cognitiveClockMillis", cognitiveClockMillis);

        CompoundTag affectTag = new CompoundTag();
        affectTag.putDouble("valence", affect.valence());
        affectTag.putDouble("arousal", affect.arousal());
        affectTag.putDouble("socialBelonging", affect.socialBelonging());
        affectTag.putDouble("griefLoad", affect.griefLoad());
        affectTag.putDouble("uncertainty", affect.uncertainty());
        root.put("affect", affectTag);

        ListTag episodeList = new ListTag();
        for (Experience experience : memory.snapshot()) {
            CompoundTag item = new CompoundTag();
            item.putLong("occurredAt", experience.occurredAt());
            item.putString("kind", experience.kind().name());
            item.putString("concept", experience.concept());
            if (experience.relatedSubject() != null) item.putUUID("relatedSubject", experience.relatedSubject());
            CompoundTag evidence = new CompoundTag();
            experience.evidence().forEach(evidence::putDouble);
            item.put("evidence", evidence);
            episodeList.add(item);
        }
        root.put("episodes", episodeList);

        ListTag relationshipList = new ListTag();
        socialModel.snapshot().forEach((other, relation) -> {
            CompoundTag item = new CompoundTag();
            item.putUUID("other", other);
            item.putDouble("familiarity", relation.familiarity());
            item.putDouble("bond", relation.bond());
            item.putDouble("trust", relation.trust());
            item.putLong("sharedEpisodes", relation.sharedEpisodes());
            item.putLong("lastContactAt", relation.lastContactAt());
            item.putBoolean("deceased", relation.deceased());
            relationshipList.add(item);
        });
        root.put("relationships", relationshipList);

        ListTag workspaceList = new ListTag();
        for (WorkspaceEntry entry : workspace.snapshot()) {
            CompoundTag item = new CompoundTag();
            item.putString("concept", entry.concept());
            item.putString("source", entry.source().name());
            item.putDouble("activation", entry.activation());
            item.putLong("lastUpdated", entry.lastUpdated());
            workspaceList.add(item);
        }
        root.put("workspace", workspaceList);
        return root;
    }

    /** Restores a subject without generating a new identity or a new biography. */
    public static PACMind load(CompoundTag root) {
        UUID id = root.hasUUID("subjectId") ? root.getUUID("subjectId") : UUID.randomUUID();
        PACMemory memory = new PACMemory();
        SocialModel social = new SocialModel();
        GlobalWorkspace workspace = new GlobalWorkspace();

        CompoundTag affectTag = root.getCompound("affect");
        AffectState affect = new AffectState(
                affectTag.getDouble("valence"), affectTag.getDouble("arousal"),
                affectTag.getDouble("socialBelonging"), affectTag.getDouble("griefLoad"),
                affectTag.getDouble("uncertainty")
        );

        ListTag episodes = root.getList("episodes", Tag.TAG_COMPOUND);
        for (int i = 0; i < episodes.size(); i++) {
            CompoundTag item = episodes.getCompound(i);
            Experience.Kind kind = parseKind(item.getString("kind"));
            UUID related = item.hasUUID("relatedSubject") ? item.getUUID("relatedSubject") : null;
            Map<String, Double> evidence = new HashMap<>();
            CompoundTag evidenceTag = item.getCompound("evidence");
            for (String key : evidenceTag.getAllKeys()) evidence.put(key, evidenceTag.getDouble(key));
            memory.remember(new Experience(item.getLong("occurredAt"), kind,
                    item.getString("concept"), related, evidence));
        }

        ListTag relationships = root.getList("relationships", Tag.TAG_COMPOUND);
        for (int i = 0; i < relationships.size(); i++) {
            CompoundTag item = relationships.getCompound(i);
            if (!item.hasUUID("other")) continue;
            social.restore(item.getUUID("other"), new Relationship(
                    item.getDouble("familiarity"), item.getDouble("bond"), item.getDouble("trust"),
                    item.getLong("sharedEpisodes"), item.getLong("lastContactAt"),
                    item.getBoolean("deceased")
            ));
        }

        ListTag workspaceItems = root.getList("workspace", Tag.TAG_COMPOUND);
        for (int i = 0; i < workspaceItems.size(); i++) {
            CompoundTag item = workspaceItems.getCompound(i);
            workspace.restore(new WorkspaceEntry(item.getString("concept"),
                    parseKind(item.getString("source")), item.getDouble("activation"),
                    item.getLong("lastUpdated")));
        }

        PACMind restored = new PACMind(id, memory, social, workspace, affect);
        restored.alive = !root.contains("alive") || root.getBoolean("alive");
        restored.cognitiveClockMillis = root.getLong("cognitiveClockMillis");
        return restored;
    }

    private double salience(Experience experience) {
        double novelty = experience.evidence("novelty", 0.0);
        double urgency = experience.evidence("urgency", 0.0);
        double personalRelevance = experience.evidence("personal_relevance", 0.25);
        double affectiveWeight = Math.abs(affect.valence()) * 0.15
                + affect.arousal() * 0.10 + affect.griefLoad() * 0.10
                + (1.0 - affect.socialBelonging()) * 0.10;
        return clamp(0.25 * personalRelevance + 0.35 * novelty + 0.30 * urgency + affectiveWeight);
    }

    private static Experience.Kind parseKind(String name) {
        try {
            return Experience.Kind.valueOf(name);
        } catch (IllegalArgumentException exception) {
            return Experience.Kind.PERCEPTION;
        }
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
