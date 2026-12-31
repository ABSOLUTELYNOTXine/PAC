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
 * Memories, social estimates, affect, the limited workspace and action-outcome
 * model belong to one subject and are never shared as mutable state.
 */
public final class PACMind {
    private final UUID subjectId;
    private final PACMemory memory;
    private final SocialModel socialModel;
    private final GlobalWorkspace workspace;
    private final PACCausalModel causalModel;
    private PACReasoningCore reasoningCore;
    private AffectState affect;
    private boolean alive = true;
    private long cognitiveClockTicks;
    private long lastInternalIntentionReviewTick = Long.MIN_VALUE;

    public PACMind(UUID subjectId) {
        this(subjectId, new PACMemory(), new SocialModel(), new GlobalWorkspace(),
                new PACCausalModel(), AffectState.neutral());
    }

    PACMind(UUID subjectId, PACMemory memory, SocialModel socialModel,
            GlobalWorkspace workspace, PACCausalModel causalModel,
            AffectState initialAffect) {
        this.subjectId = Objects.requireNonNull(subjectId, "subjectId");
        this.memory = Objects.requireNonNull(memory, "memory");
        this.socialModel = Objects.requireNonNull(socialModel, "socialModel");
        this.workspace = Objects.requireNonNull(workspace, "workspace");
        this.causalModel = Objects.requireNonNull(causalModel, "causalModel");
        this.affect = Objects.requireNonNull(initialAffect, "initialAffect");
        this.reasoningCore = new PACReasoningCore(subjectId);
    }

    /** Converts a heard utterance into this subject's own remembered experience. */
    public synchronized void hear(SpeechMessage message) {
        if (message == null || !alive
                || (message.recipientId() != null && !message.recipientId().equals(subjectId))) return;
        double personalRelevance = message.recipientId() != null ? 0.9D : 0.4D;
        double urgency = switch (message.act()) {
            case WARNING -> 0.85D;
            case REQUEST -> 0.55D;
            case QUESTION -> 0.40D;
            default -> 0.20D;
        };
        double novelty = switch (message.act()) {
            case STATEMENT -> 0.68D;
            case QUESTION -> 0.66D;
            case EXPLANATION -> 0.62D;
            case WARNING -> 0.78D;
            case DISAGREEMENT -> 0.64D;
            case APOLOGY -> 0.55D;
            case OFFER -> 0.42D;
            case REQUEST -> 0.40D;
            case GREETING, FAREWELL -> 0.10D;
        };
        double warmth = switch (message.act()) {
            case GREETING -> 0.65D;
            case APOLOGY -> 0.80D;
            case OFFER -> 0.60D;
            case FAREWELL -> 0.55D;
            case WARNING, DISAGREEMENT -> 0.25D;
            default -> 0.50D;
        };
        // Reliability remains neutral until the subject has evidence from outcomes.
        // A pragmatic label alone must not make a speaker trusted or distrusted.
        experience(new Experience(
                message.createdAt(),
                Experience.Kind.COMMUNICATION,
                message.act().name() + " from " + message.speakerName() + ": " + message.content(),
                message.speakerId(),
                Map.of(
                        "personal_relevance", personalRelevance,
                        "urgency", urgency,
                        "novelty", novelty,
                        "warmth", warmth,
                        "reliability", 0.5D
                )
        ));
    }

    /**
     * Retrieves the latest earlier message from one particular conversation partner.
     * The current utterance is excluded so a reply cannot mistake the question
     * being answered for a remembered prior statement.
     */
    public synchronized String lastCommunicationFrom(UUID speakerId, String currentUtterance) {
        if (speakerId == null) return null;
        List<Experience> episodes = memory.snapshot();
        for (int index = episodes.size() - 1; index >= 0; index--) {
            Experience episode = episodes.get(index);
            if (episode.kind() != Experience.Kind.COMMUNICATION
                    || !speakerId.equals(episode.relatedSubject())) {
                continue;
            }
            String concept = episode.concept();
            int separator = concept.indexOf(": ");
            String content = separator >= 0 ? concept.substring(separator + 2) : concept;
            if (currentUtterance != null && content.equals(currentUtterance)) {
                continue;
            }
            return content;
        }
        return null;
    }

    /**
     * Returns recent surface categories that this subject personally perceived.
     * The method never queries the Minecraft world; it only reads autobiographical
     * perception episodes and filters them by their simulation-tick timestamps.
     */
    public synchronized List<String> recentlyObservedSurfaceContexts(
            long nowTicks, long maximumAgeTicks, int limit) {
        if (maximumAgeTicks < 0L || limit <= 0) return List.of();
        java.util.LinkedHashSet<String> contexts = new java.util.LinkedHashSet<>();
        List<Experience> episodes = memory.snapshot();
        for (int index = episodes.size() - 1; index >= 0 && contexts.size() < limit; index--) {
            Experience episode = episodes.get(index);
            if (episode.kind() != Experience.Kind.PERCEPTION
                    || nowTicks < episode.occurredAt()
                    || nowTicks - episode.occurredAt() > maximumAgeTicks
                    || !episode.concept().startsWith("visible_surface:")) {
                continue;
            }
            String observed = episode.concept().substring("visible_surface:".length());
            int coordinateStart = observed.indexOf('@');
            String context = coordinateStart >= 0
                    ? observed.substring(0, coordinateStart) : observed;
            if (!context.isBlank()) contexts.add(context);
        }
        return List.copyOf(contexts);
    }

    public synchronized List<Experience> recentExperiences(int limit) {
        return memory.recent(limit);
    }

    /** Searches the complete bounded autobiographical store, not only its recent tail. */
    public synchronized boolean hasExperienceConceptPrefix(
            Experience.Kind kind,
            String prefix
    ) {
        if (kind == null || prefix == null || prefix.isBlank()) return false;
        return memory.snapshot().stream().anyMatch(experience ->
                experience.kind() == kind && experience.concept().startsWith(prefix));
    }

    public synchronized Relationship relationshipWith(UUID other) {
        return socialModel.relationshipWith(other);
    }

    /** Records a directly experienced attack as personal evidence about its source. */
    public synchronized void recordAggression(
            UUID aggressorId, String aggressorName, double severity, long occurredAt) {
        if (!alive || aggressorId == null || aggressorId.equals(subjectId)) return;
        socialModel.observeAggression(aggressorId, severity, occurredAt);
        experience(new Experience(
                occurredAt,
                Experience.Kind.THREAT,
                "was_hit_by:" + (aggressorName == null ? "unknown" : aggressorName),
                aggressorId,
                Map.of(
                        "personal_relevance", 1.0D,
                        "urgency", 0.9D,
                        "severity", clamp(severity, 0.0D, 1.0D),
                        "novelty", 0.35D
                )
        ));
    }

    /** A recognized apology repairs trust cautiously while preserving the memory. */
    public synchronized void acceptApology(UUID apologizerId, long occurredAt) {
        if (!alive || apologizerId == null || apologizerId.equals(subjectId)) return;
        experience(new Experience(
                occurredAt,
                Experience.Kind.SOCIAL_INTERACTION,
                "apology_received",
                apologizerId,
                Map.of(
                        "warmth", 0.78D,
                        "reliability", 0.58D,
                        "personal_relevance", 0.85D,
                        "novelty", 0.15D
                )
        ));
        socialModel.acceptApology(apologizerId, occurredAt);
    }

    public synchronized double socialHostilityToward(UUID other) {
        return socialModel.hostilityToward(other);
    }

    /** A report is stored as second-hand evidence, never as a direct encounter. */
    public synchronized void receiveSocialReport(
            UUID reportedPerson, String reportedName, double hostility,
            double reliability, UUID reporter, long occurredAt) {
        if (!alive || reportedPerson == null || reportedPerson.equals(subjectId)
                || reporter == null || reporter.equals(subjectId)) return;
        socialModel.receiveReport(reportedPerson, hostility, reliability, occurredAt);
        experience(new Experience(
                occurredAt,
                Experience.Kind.REFLECTION,
                "social_report_about:" + (reportedName == null ? "unknown" : reportedName),
                reporter,
                Map.of(
                        "reported_hostility", clamp(hostility, 0.0D, 1.0D),
                        "report_reliability", clamp(reliability, 0.0D, 1.0D),
                        "personal_relevance", 0.55D,
                        "novelty", 0.25D
                )
        ));
    }

    /**
     * Returns the confidence carried by the latest second-hand report about a named person.
     * The value is personal evidence for this subject, not a shared tribe-wide score.
     */
    public synchronized double latestSocialReportReliability(String reportedName) {
        if (reportedName == null || reportedName.isBlank()) return 0.0D;
        String concept = "social_report_about:" + reportedName.strip();
        List<Experience> episodes = memory.snapshot();
        for (int index = episodes.size() - 1; index >= 0; index--) {
            Experience episode = episodes.get(index);
            if (episode.kind() == Experience.Kind.REFLECTION
                    && episode.concept().equals(concept)) {
                return clamp(episode.evidence("report_reliability", 0.55D), 0.0D, 1.0D);
            }
        }
        return 0.0D;
    }

    /** Predicts the result of an action in a context previously experienced by this subject. */
    public synchronized PACCausalModel.Prediction predictActionOutcome(String action, String context) {
        return causalModel.predict(action, context);
    }

    /**
     * Learns from a result observed after the subject itself issued an action.
     * This is a small empirical intervention model, not proof of general causal discovery.
     */
    public synchronized double observeActionOutcome(String action, String context,
                                                     double predictedEffect, double observedEffect,
                                                     long occurredAt) {
        if (!alive) return 0.0D;
        double controlBaseline = causalModel.predictControlEffect(context);
        double observedNetEffect = clamp(observedEffect - controlBaseline, -1.0D, 1.0D);
        double predictionError = causalModel.observe(
                action, context, predictedEffect, observedEffect, occurredAt);
        experience(new Experience(
                occurredAt,
                Experience.Kind.ACTION_OUTCOME,
                "intervention:" + action + ":" + context,
                null,
                Map.of(
                        "predicted_effect", clamp(predictedEffect, -1.0D, 1.0D),
                        "observed_effect", observedNetEffect,
                        "raw_observed_effect", clamp(observedEffect, -1.0D, 1.0D),
                        "control_baseline", controlBaseline,
                        "absolute_prediction_error", predictionError,
                        "model_confidence", causalModel.predict(action, context).confidence()
                )
        ));
        return predictionError;
    }

    /** Records a randomized no-action outcome for comparison with an intervention. */
    public synchronized double observeControlOutcome(String context, double observedOutcome,
                                                     long occurredAt) {
        if (!alive) return 0.0D;
        double predictedOutcome = causalModel.predictControlEffect(context);
        double predictionError = causalModel.observeControl(context, observedOutcome, occurredAt);
        experience(new Experience(
                occurredAt,
                Experience.Kind.ACTION_OUTCOME,
                "control:no_action:" + context,
                null,
                Map.of(
                        "predicted_effect", clamp(predictedOutcome, -1.0D, 1.0D),
                        "observed_effect", clamp(observedOutcome, -1.0D, 1.0D),
                        "absolute_prediction_error", predictionError,
                        "control_samples", (double) causalModel.controlSamples(context)
                )
        ));
        return predictionError;
    }

    public synchronized int learnedActionContexts() {
        return causalModel.size();
    }

    public synchronized int learnedControlContexts() {
        return causalModel.controlContextCount();
    }

    public synchronized void experience(Experience experience) {
        if (!alive) return;
        cognitiveClockTicks = Math.max(cognitiveClockTicks, experience.occurredAt());
        memory.remember(experience);
        reasoningCore.observe(experience);

        if (experience.kind() == Experience.Kind.SOCIAL_INTERACTION
                && experience.relatedSubject() != null) {
            double warmth = experience.evidence("warmth", 0.5D);
            double reliability = experience.evidence("reliability", 0.5D);
            socialModel.observeInteraction(experience.relatedSubject(), warmth, reliability,
                    experience.occurredAt());
            affect = affect.afterSupportiveContact((warmth + reliability) / 2.0D);
        } else if (experience.kind() == Experience.Kind.COMMUNICATION
                && experience.relatedSubject() != null) {
            double warmth = experience.evidence("warmth", 0.5D);
            double reliability = experience.evidence("reliability", 0.5D);
            socialModel.observeInteraction(experience.relatedSubject(), warmth, reliability,
                    experience.occurredAt());
            double supportiveSignal = clamp((warmth - 0.5D) * 2.0D, 0.0D, 1.0D);
            if (supportiveSignal > 0.0D) {
                affect = affect.afterSupportiveContact(supportiveSignal);
            }
        } else if (experience.kind() == Experience.Kind.SOCIAL_OBSERVATION
                && experience.relatedSubject() != null) {
            double familiarity = experience.evidence("familiarity", 0.25D);
            socialModel.observePresence(experience.relatedSubject(), familiarity, experience.occurredAt());
            affect = affect.afterSocialPresence(familiarity);
        } else if (experience.kind() == Experience.Kind.SOCIAL_LOSS
                && experience.relatedSubject() != null) {
            UUID lostSubject = experience.relatedSubject();
            Relationship relationship = socialModel.relationshipWith(lostSubject);
            double history = Math.min(1.0D, memory.countRelated(lostSubject) / 20.0D);
            socialModel.markDeceased(lostSubject);
            affect = affect.afterSocialLoss(relationship.bond(), relationship.familiarity(), history);
        } else if (experience.kind() == Experience.Kind.MEMORY_CUE
                && experience.relatedSubject() != null) {
            affect = affect.afterReminder(experience.evidence("relevance", 0.5D));
        }

        workspace.admit(experience.concept(), experience.kind(),
                salience(experience), experience.occurredAt());
    }

    /**
     * Advances affect and workspace decay while keeping all event timestamps
     * on Minecraft's 20 Hz simulation-tick scale.
     */
    public synchronized void advance(double elapsedSeconds) {
        if (!alive || elapsedSeconds <= 0.0D) return;
        long elapsedTicks = Math.max(1L, Math.round(elapsedSeconds * 20.0D));
        advanceAtTick(elapsedSeconds, cognitiveClockTicks + elapsedTicks);
    }

    /** Uses the authoritative world game-time tick to keep synthetic events aligned. */
    public synchronized void advance(double elapsedSeconds, long simulationTick) {
        if (!alive || elapsedSeconds <= 0.0D) return;
        advanceAtTick(elapsedSeconds, Math.max(cognitiveClockTicks, simulationTick));
    }

    private void advanceAtTick(double elapsedSeconds, long simulationTick) {
        affect = affect.advance(elapsedSeconds);
        workspace.advance(elapsedSeconds);
        cognitiveClockTicks = Math.max(cognitiveClockTicks, simulationTick);
        reasoningCore.advance(cognitiveClockTicks);
        if (Math.floorMod(cognitiveClockTicks, 10L) == 0L) {
            refreshCognitiveGoalAttention();
        }

        // This is an internal relevance signal, not a command or a goal object.
        double socialPressure = 1.0D - affect.socialBelonging();
        if (socialPressure > 0.45D) {
            workspace.admit("social_connection_tension", Experience.Kind.SOCIAL_OBSERVATION,
                    clamp((socialPressure - 0.35D) * 0.55D, 0.0D, 1.0D), cognitiveClockTicks);
        }
    }

    /**
     * Reintroduces the strongest open cognitive goals into the limited workspace.
     * This is an attention update only: it does not issue movement or interaction commands.
     * Re-admission is periodic, so active goals persist through normal workspace decay.
     */
    private void refreshCognitiveGoalAttention() {
        for (PACReasoningCore.GoalSnapshot goal : reasoningCore.prioritizedGoals(2)) {
            boolean adopted = goal.status() == PACReasoningCore.GoalStatus.ADOPTED;
            double activation = clamp(
                    (adopted ? 0.42D : 0.24D)
                            + goal.priority() * (adopted ? 0.52D : 0.62D),
                    0.0D, 0.90D
            );
            String concept = "cognitive_goal:"
                    + goal.kind().name().toLowerCase(java.util.Locale.ROOT)
                    + ":" + goal.target();
            workspace.admit(concept, Experience.Kind.REFLECTION,
                    activation, cognitiveClockTicks);
        }
    }

    public synchronized long cognitiveClockTicks() {
        return cognitiveClockTicks;
    }

    /**
     * Claims a private review slot only when the subject has an open personal
     * intention. The timestamp is persisted so reloads cannot restart the cadence.
     */
    public synchronized boolean tryBeginInternalIntentionReview(
            long simulationTick, long minimumIntervalTicks
    ) {
        if (!alive || minimumIntervalTicks < 1L
                || !reasoningCore.hasReviewableIntentions()) {
            return false;
        }
        if (lastInternalIntentionReviewTick != Long.MIN_VALUE
                && simulationTick >= lastInternalIntentionReviewTick
                && simulationTick - lastInternalIntentionReviewTick < minimumIntervalTicks) {
            return false;
        }
        lastInternalIntentionReviewTick = simulationTick;
        return true;
    }

    public synchronized long lastInternalIntentionReviewTick() {
        return lastInternalIntentionReviewTick;
    }

    /** Adds an individually grounded world relation to the subject's beliefs. */
    public synchronized PACReasoningCore.BeliefSnapshot recordWorldRelation(
            String subject, String predicate, String object, boolean positive,
            double confidence, String provenance, long occurredAt) {
        if (!alive) return null;
        cognitiveClockTicks = Math.max(cognitiveClockTicks, occurredAt);
        return reasoningCore.recordWorldRelation(
                subject, predicate, object, positive, confidence, provenance, occurredAt);
    }

    public synchronized PACReasoningCore reasoningCore() {
        return reasoningCore;
    }

    /**
     * Operational drive estimates for goal arbitration. They are derived from
     * individually learned state and recent experience; they are not claims
     * about subjective feelings.
     */
    public synchronized MotivationSnapshot motivationSnapshot() {
        List<Experience> recent = memory.recent(10);
        double novelty = recent.isEmpty() ? 0.0D
                : recent.stream().mapToDouble(item -> item.evidence("novelty", 0.0D)).average().orElse(0.0D);
        List<WorkspaceEntry> attended = workspace.snapshot();
        double attention = attended.isEmpty() ? 0.0D : attended.get(0).activation();
        String focus = attended.isEmpty() ? "idle" : attended.get(0).concept();

        double curiosity = clamp(
                0.15D + 0.55D * affect.uncertainty() + 0.20D * novelty + 0.10D * attention,
                0.0D, 1.0D
        );
        // Neutral belonging should still permit initial social approach.
        // Sustained supportive contact lowers the drive; social loss raises it.
        double socialApproach = clamp(
                0.25D + (1.0D - affect.socialBelonging()) * 0.75D, 0.0D, 1.0D
        );
        return new MotivationSnapshot(curiosity, socialApproach, attention, focus);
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
        root.putInt("mindSchemaVersion", 4);
        root.putLong("cognitiveClockTicks", cognitiveClockTicks);
        root.putLong("lastInternalIntentionReviewTick", lastInternalIntentionReviewTick);
        // Derived legacy field allows older builds to read a compatible clock.
        root.putLong("cognitiveClockMillis", cognitiveClockTicks * 50L);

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

        ListTag hostilityList = new ListTag();
        socialModel.hostilitySnapshot().forEach((other, value) -> {
            CompoundTag item = new CompoundTag();
            item.putUUID("other", other);
            item.putDouble("value", value);
            hostilityList.add(item);
        });
        root.put("social_hostility", hostilityList);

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
        root.put("causal_model", causalModel.save());
        root.put("reasoning_core", reasoningCore.save());
        return root;
    }

    /** Restores a subject without generating a new identity or a new biography. */
    public static PACMind load(CompoundTag root) {
        return load(root, null);
    }

    public static PACMind load(CompoundTag root, String currentDimension) {
        UUID id = root.hasUUID("subjectId") ? root.getUUID("subjectId") : UUID.randomUUID();
        PACMemory memory = new PACMemory();
        SocialModel social = new SocialModel();
        GlobalWorkspace workspace = new GlobalWorkspace();
        PACCausalModel causalModel = PACCausalModel.load(root.getCompound("causal_model"));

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

        ListTag hostilityItems = root.getList("social_hostility", Tag.TAG_COMPOUND);
        for (int i = 0; i < hostilityItems.size(); i++) {
            CompoundTag item = hostilityItems.getCompound(i);
            if (item.hasUUID("other")) {
                social.restoreHostility(item.getUUID("other"), item.getDouble("value"));
            }
        }

        ListTag workspaceItems = root.getList("workspace", Tag.TAG_COMPOUND);
        for (int i = 0; i < workspaceItems.size(); i++) {
            CompoundTag item = workspaceItems.getCompound(i);
            workspace.restore(new WorkspaceEntry(item.getString("concept"),
                    parseKind(item.getString("source")), item.getDouble("activation"),
                    item.getLong("lastUpdated")));
        }

        PACMind restored = new PACMind(id, memory, social, workspace, causalModel, affect);
        restored.reasoningCore = PACReasoningCore.load(
                root.getCompound("reasoning_core"), id, currentDimension);
        restored.alive = !root.contains("alive") || root.getBoolean("alive");
        restored.lastInternalIntentionReviewTick = root.contains("lastInternalIntentionReviewTick")
                ? root.getLong("lastInternalIntentionReviewTick") : Long.MIN_VALUE;
        long migratedClockTicks;
        if (root.contains("cognitiveClockTicks")) {
            migratedClockTicks = root.getLong("cognitiveClockTicks");
        } else if (root.contains("cognitiveClockMillis")) {
            migratedClockTicks = Math.max(0L, root.getLong("cognitiveClockMillis") / 50L);
        } else {
            migratedClockTicks = 0L;
        }

        long latestEpisodeTick = memory.snapshot().stream()
                .mapToLong(Experience::occurredAt).max().orElse(0L);
        long latestWorkspaceTick = workspace.snapshot().stream()
                .mapToLong(WorkspaceEntry::lastUpdated).max().orElse(0L);
        long latestRelationshipTick = social.snapshot().values().stream()
                .mapToLong(Relationship::lastContactAt).max().orElse(0L);
        restored.cognitiveClockTicks = Math.max(migratedClockTicks,
                Math.max(latestEpisodeTick, Math.max(latestWorkspaceTick, latestRelationshipTick)));
        return restored;
    }

    private double salience(Experience experience) {
        double novelty = experience.evidence("novelty", 0.0D);
        double urgency = experience.evidence("urgency", 0.0D);
        double personalRelevance = experience.evidence("personal_relevance", 0.25D);
        double affectiveWeight = Math.abs(affect.valence()) * 0.15D
                + affect.arousal() * 0.10D + affect.griefLoad() * 0.10D
                + (1.0D - affect.socialBelonging()) * 0.10D;
        return clamp(0.25D * personalRelevance + 0.35D * novelty + 0.30D * urgency
                + affectiveWeight, 0.0D, 1.0D);
    }

    private static Experience.Kind parseKind(String name) {
        try {
            return Experience.Kind.valueOf(name);
        } catch (IllegalArgumentException exception) {
            return Experience.Kind.PERCEPTION;
        }
    }

    private static double clamp(double value, double min, double max) {
        return Math.max(min, Math.min(max, value));
    }

    public record MotivationSnapshot(double curiosity, double socialApproach,
                                      double attentionActivation, String attendedConcept) {
    }

    public record MindSnapshot(UUID subjectId, boolean alive, AffectState affect,
                               int autobiographicalEpisodeCount, int knownRelationships,
                               int livingKnownRelationships, List<WorkspaceEntry> attendedContents) {
        public MindSnapshot { attendedContents = List.copyOf(attendedContents); }
    }
}
