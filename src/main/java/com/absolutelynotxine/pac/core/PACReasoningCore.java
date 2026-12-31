package com.absolutelynotxine.pac.core;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;

import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.Deque;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.UUID;

/**
 * Individually persistent, evidence-driven reasoning subsystem.
 * It is separate from the motor controller and language generator and makes
 * no claim about subjective consciousness.
 */
public final class PACReasoningCore {
    public static final int MAX_BELIEFS = 256;
    public static final int MAX_WORLD_RELATIONS = 256;
    public static final int MAX_HYPOTHESES = 64;
    public static final int MAX_GOALS = 32;
    public static final int MAX_REFLECTIONS = 64;
    public static final int MAX_TRACE = 128;
    public static final int MAX_EVIDENCE_PER_BELIEF = 24;
    private static final int REASONING_INTERVAL_TICKS = 10;
    private static final int MAX_INFERENCES_PER_PASS = 96;
    private static final double SURPRISE_THRESHOLD = 0.25D;
    private static final String UNIMPLEMENTED_INTENT_PREFIX = "unimplemented_intent_proposal:";
    private static final List<String> TRANSITIVE_PREDICATES =
            List.of("is_a", "part_of", "located_in");

    private final UUID subjectId;
    private final LinkedHashMap<String, BeliefState> beliefs = new LinkedHashMap<>();
    private final LinkedHashMap<String, WorldRelation> worldRelations = new LinkedHashMap<>();
    private final LinkedHashMap<String, HypothesisState> hypotheses = new LinkedHashMap<>();
    private final LinkedHashMap<String, GoalState> goals = new LinkedHashMap<>();
    private final LinkedHashMap<String, CapabilityState> capabilities = new LinkedHashMap<>();
    private final Deque<Reflection> reflections = new ArrayDeque<>();
    private final Deque<ReasoningStep> reasoningTrace = new ArrayDeque<>();
    private long lastReasoningTick = Long.MIN_VALUE;
    private boolean deductionDirty = true;
    private long revision;

    public PACReasoningCore(UUID subjectId) {
        this.subjectId = Objects.requireNonNull(subjectId, "subjectId");
    }

    /**
     * Adds a grounded subject-predicate-object relation. Provenance distinguishes
     * direct perception, discovery, demonstration and later inference.
     */
    public synchronized BeliefSnapshot recordWorldRelation(
            String subject, String predicate, String object, boolean positive,
            double evidenceConfidence, String provenance, long occurredAt
    ) {
        String s = term(subject, "subject");
        String p = term(predicate, "predicate");
        String o = term(object, "object");
        String source = provenance == null || provenance.isBlank() ? "unspecified" : provenance.strip();
        double quality = evidenceQuality(evidenceConfidence);
        String proposition = propositionKey(s, p, o);
        String evidenceId = stableId("evidence",
                proposition + "|" + positive + "|" + occurredAt + "|" + source);
        String relationId = proposition + "|" + positive;

        worldRelations.remove(relationId);
        worldRelations.put(relationId, new WorldRelation(
                s, p, o, positive, quality, source, evidenceId, occurredAt
        ));
        trimMap(worldRelations, MAX_WORLD_RELATIONS);
        applyEvidence(s, p, o, positive, quality, source, evidenceId, occurredAt, false);
        deductionDirty = true;
        revision++;
        updateContradictionGoals(occurredAt);
        return beliefFor(s, p, o);
    }

    /**
     * Ingests an autobiographical episode without treating arbitrary natural
     * language as fact. Speech must be grounded by a separate evidence adapter.
     */
    public synchronized void observe(Experience experience) {
        if (experience == null) return;
        String eventId = stableId("episode", subjectId + "|" + experience.occurredAt()
                + "|" + experience.kind().name() + "|" + experience.concept()
                + "|" + experience.relatedSubject());
        addTrace("experience", "Stored personal "
                + experience.kind().name().toLowerCase(Locale.ROOT) + " episode: "
                + shorten(experience.concept(), 128), experience.occurredAt());

        if (isUnexecutedIntentProposal(experience)) {
            String proposedIntent = experience.concept()
                    .substring(UNIMPLEMENTED_INTENT_PREFIX.length()).strip();
            if (!proposedIntent.isBlank()) {
                considerProposedIntention(proposedIntent, experience.relatedSubject(),
                        experience.evidence("personal_relevance", 0.5D), experience.occurredAt());
            }
            return;
        }

        double novelty = clamp(experience.evidence("novelty", 0.0D), 0.0D, 1.0D);
        if (novelty >= 0.60D) {
            String noveltyTarget = experience.concept();
            if (experience.kind() == Experience.Kind.PERCEPTION
                    && noveltyTarget.startsWith("visible_surface:")) {
                int coordinate = noveltyTarget.indexOf('@');
                if (coordinate >= 0) noveltyTarget = noveltyTarget.substring(0, coordinate);
            }
            upsertGoal(GoalKind.UNDERSTAND_NOVEL_EXPERIENCE,
                    experience.kind().name() + ":" + shorten(noveltyTarget, 180),
                    0.25D + novelty * 0.55D,
                    "A personally experienced event was marked as novel; its significance is not yet established.",
                    experience.occurredAt());
        }

        if (experience.kind() == Experience.Kind.DISCOVERY) {
            recordWorldRelation("self:" + subjectId, "personally_discovered",
                    shorten(experience.concept(), 220), true,
                    experience.evidence("reliability", 0.68D),
                    "personal_discovery_episode", experience.occurredAt());
        } else if (experience.kind() == Experience.Kind.ACTION_OUTCOME) {
            observeActionOutcome(experience, eventId);
        }
    }

    private static boolean isUnexecutedIntentProposal(Experience experience) {
        return experience.kind() == Experience.Kind.REFLECTION
                && experience.concept().startsWith(UNIMPLEMENTED_INTENT_PREFIX)
                && experience.evidence("proposal_only", 0.0D) >= 0.5D
                && experience.evidence("executed", 1.0D) <= 0.0D;
    }

    /**
     * Promotes a preserved language proposal into an individually owned,
     * revisitable cognitive goal. This records consideration only: it does not
     * schedule a motor action, mark an attempt, or assert that the proposal is feasible.
     */
    public synchronized GoalSnapshot considerProposedIntention(
            String proposedIntent, UUID contextSubject, double personalRelevance, long occurredAt
    ) {
        String intention = normalizeProposedIntention(proposedIntent);
        String context = contextSubject == null
                ? "private reflection"
                : "an exchange with subject " + contextSubject;
        String rationale = "The subject proposed this intention during " + context
                + ". It remains under consideration and has not been adopted, attempted, or executed.";
        double priority = clamp(0.30D + clamp(personalRelevance, 0.0D, 1.0D) * 0.40D,
                0.0D, 1.0D);
        String id = goalId(GoalKind.CONSIDER_PROPOSED_INTENTION, intention);
        GoalState previous = goals.get(id);
        upsertGoal(GoalKind.CONSIDER_PROPOSED_INTENTION, intention, priority, rationale, occurredAt);
        GoalState goal = goals.get(id);
        if (goal != null && (previous == null || previous.status != GoalStatus.ADOPTED)) {
            addTrace("intention_proposal",
                    "Preserved a subject-generated intention for consideration: "
                            + intention + ". No motor action was executed.", occurredAt);
        }
        return goal == null ? null : goal.snapshot();
    }

    /**
     * Adopts a proposal as an ongoing personal goal without implying execution.
     * The existing motor adapter remains the only authority for implemented actions.
     */
    public synchronized boolean adoptProposedIntention(
            String proposedIntent, String rationale, long occurredAt
    ) {
        GoalState goal = proposedIntentionGoal(proposedIntent);
        if (goal == null || goal.status != GoalStatus.ACTIVE) return false;
        goal.status = GoalStatus.ADOPTED;
        String reason = rationale == null || rationale.isBlank()
                ? "The subject chose to retain this intention as a personal goal."
                : shorten(rationale, 220);
        goal.rationale = shorten(reason
                + " Adoption does not mean the intention has been attempted or executed.", 300);
        goal.outcome = "Adopted as a personal goal; no action execution is implied.";
        goal.updatedAt = occurredAt;
        String adoptionRecord = "The subject adopted a proposed intention as a continuing personal goal: "
                + goal.target + ". No motor action was executed by this decision.";
        addReflection(new Reflection(
                stableId("intention-review", goal.id + "|adopted|" + occurredAt),
                "intention_adopted", goal.target, goal.priority, 1.0D, 0.0D,
                adoptionRecord, occurredAt));
        addTrace("intention_adopted", adoptionRecord, occurredAt);
        revision++;
        return true;
    }

    /**
     * Applies an explicit language-faculty review only to a proposal that is
     * still present in this subject's own open intention set.
     */
    public synchronized boolean reviewProposedIntention(
            String reviewedIntent, IntentionReviewDecision decision,
            String revisedIntent, UUID contextSubject, long occurredAt
    ) {
        if (decision == null || decision == IntentionReviewDecision.NONE) return false;
        if (decision == IntentionReviewDecision.PROPOSE) {
            if (contextSubject != null || reviewedIntent != null && !reviewedIntent.isBlank()
                    || revisedIntent == null || revisedIntent.isBlank()) {
                return false;
            }
            GoalState existing = proposedIntentionGoal(revisedIntent);
            if (existing != null && existing.isOpen()) return false;
            long openIntentionCount = goals.values().stream()
                    .filter(goal -> goal.kind == GoalKind.CONSIDER_PROPOSED_INTENTION && goal.isOpen())
                    .count();
            if (openIntentionCount >= 2L) return false;
            GoalSnapshot proposal = considerProposedIntention(
                    revisedIntent, null, 0.65D, occurredAt);
            if (proposal == null) return false;
            String record = "During private deliberation, the subject formed a new personal intention: "
                    + proposal.target() + ". It remains a proposal and has not been attempted or executed.";
            addReflection(new Reflection(
                    stableId("intention-review", proposal.id() + "|self-proposed|" + occurredAt),
                    "intention_self_proposed", proposal.target(), proposal.priority(),
                    0.5D, 0.0D, record, occurredAt));
            addTrace("intention_self_proposed", record, occurredAt);
            revision++;
            return true;
        }
        GoalState goal = proposedIntentionGoal(reviewedIntent);
        if (goal == null || !goal.isOpen() || !isVisibleProposedIntention(goal)) {
            return false;
        }

        String rationale = contextSubject == null
                ? "The subject privately reconsidered this intention."
                : "The subject reviewed this intention during an exchange with subject "
                        + contextSubject + ".";
        return switch (decision) {
            case NONE, PROPOSE -> false;
            case ADOPT -> adoptProposedIntention(reviewedIntent,
                    rationale + " It was retained as a personal goal, not executed.", occurredAt);
            case ABANDON -> abandonProposedIntention(reviewedIntent,
                    rationale + " The subject chose not to pursue it.", occurredAt);
            case REVISE -> {
                if (revisedIntent == null || revisedIntent.isBlank()
                        || reviewedIntent.strip().equalsIgnoreCase(revisedIntent.strip())) {
                    yield false;
                }
                GoalSnapshot revised = reviseProposedIntention(
                        reviewedIntent, revisedIntent, contextSubject,
                        rationale + " The earlier wording was replaced.", occurredAt);
                yield revised != null;
            }
        };
    }

    /** Abandons a considered or adopted intention while retaining its history. */
    public synchronized boolean abandonProposedIntention(
            String proposedIntent, String rationale, long occurredAt
    ) {
        GoalState goal = proposedIntentionGoal(proposedIntent);
        if (goal == null || !goal.isOpen()) return false;
        goal.status = GoalStatus.ABANDONED;
        goal.outcome = shorten(rationale == null || rationale.isBlank()
                ? "The subject chose not to pursue this intention."
                : rationale, 256);
        goal.updatedAt = occurredAt;
        addReflection(new Reflection(stableId("intention-review", goal.id + "|abandoned|" + occurredAt),
                "intention_abandoned", goal.target, goal.priority, 0.0D, 0.0D,
                "The subject abandoned a previously considered intention. " + goal.outcome, occurredAt));
        addTrace("intention_abandoned",
                "The subject abandoned the proposed intention: " + goal.target
                        + ". It was not executed.", occurredAt);
        revision++;
        return true;
    }

    /**
     * Replaces an earlier proposal with a revised one. The prior wording is
     * retained as abandoned history; the revised wording becomes a new proposal.
     */
    public synchronized GoalSnapshot reviseProposedIntention(
            String previousIntent, String revisedIntent, UUID contextSubject,
            String rationale, long occurredAt
    ) {
        String revised = normalizeProposedIntention(revisedIntent);
        String previous = normalizeProposedIntention(previousIntent);
        if (previous.equalsIgnoreCase(revised)) {
            GoalState existing = proposedIntentionGoal(previous);
            return existing == null ? null : existing.snapshot();
        }
        abandonProposedIntention(previous,
                rationale == null || rationale.isBlank()
                        ? "The subject replaced this wording with a revised intention."
                        : rationale,
                occurredAt);
        return considerProposedIntention(revised, contextSubject, 0.6D, occurredAt);
    }

    private GoalState proposedIntentionGoal(String proposedIntent) {
        String intention = normalizeProposedIntention(proposedIntent);
        return goals.get(goalId(GoalKind.CONSIDER_PROPOSED_INTENTION, intention));
    }

    private static String normalizeProposedIntention(String value) {
        if (value == null) throw new IllegalArgumentException("proposedIntent must not be null");
        String normalized = value.replaceAll("[\\r\\n\\t]+", " ")
                .replaceAll("[\\p{Cc}&&[^ ]]", " ")
                .replaceAll("\\s{2,}", " ")
                .strip();
        if (normalized.isBlank()) throw new IllegalArgumentException("proposedIntent must not be blank");
        // GoalState stores targets at 240 characters; use the same limit for
        // lookups so long model proposals can still be adopted or abandoned.
        if (normalized.length() > 240) normalized = normalized.substring(0, 240).stripTrailing();
        return normalized;
    }

    private void observeActionOutcome(Experience experience, String eventId) {
        ActionContext parsed = parseActionContext(experience.concept());
        String action = parsed.action();
        String context = parsed.context();
        double predicted = clamp(experience.evidence("predicted_effect", 0.0D), -1.0D, 1.0D);
        double observed = clamp(experience.evidence("observed_effect", 0.0D), -1.0D, 1.0D);
        double error = clamp(experience.evidence(
                "absolute_prediction_error", Math.abs(predicted - observed)), 0.0D, 2.0D);
        double modelConfidence = clamp(experience.evidence("model_confidence", 0.0D), 0.0D, 1.0D);

        CapabilityState capability = null;
        if (!"no_action_control".equals(action)) {
            capability = capabilities.computeIfAbsent(action, ignored -> new CapabilityState(action));
            capability.observe(predicted, observed, error, experience.occurredAt());
            revision++;
        }

        boolean controlTrial = "no_action_control".equals(action);
        double rawObserved = clamp(experience.evidence("raw_observed_effect", observed), -1.0D, 1.0D);
        double controlBaseline = clamp(experience.evidence("control_baseline", 0.0D), -1.0D, 1.0D);
        String outcome = observed > 0.05D ? "positive_progress"
                : observed < -0.05D ? "negative_progress" : "no_clear_progress";
        recordWorldRelation(
                controlTrial ? "context:" + context : "self:" + subjectId,
                controlTrial ? "no_action_outcome" : "produced_outcome:" + action + "@" + context,
                outcome, true,
                Math.max(0.52D, 0.52D + (1.0D - Math.min(1.0D, error)) * 0.40D),
                controlTrial ? "randomized_no_action_control" : "control_adjusted_action_outcome",
                experience.occurredAt());

        String reflectionText = (controlTrial ? "No-action control in " : "Action " + action + " in ")
                + context + " was expected to produce " + format(predicted)
                + " but produced " + format(observed)
                + (controlTrial ? "." : " after a raw outcome of " + format(rawObserved)
                + " and no-action baseline " + format(controlBaseline) + ".")
                + " Absolute prediction error was " + format(error) + ".";
        addReflection(new Reflection(eventId, action, context, predicted, observed,
                error, reflectionText, experience.occurredAt()));
        addTrace("reflection", reflectionText, experience.occurredAt());

        if (error >= SURPRISE_THRESHOLD) {
            String target = action + "@" + context;
            proposeHypothesis(target,
                    "The effect of " + action + " may depend on context " + context + ".",
                    "A large prediction error occurred in this context; context dependence is one testable explanation.",
                    0.50D, List.of(eventId), experience.occurredAt());
            proposeHypothesis(target,
                    "The current effect estimate for " + action + " may be poorly calibrated.",
                    "The outcome differed from the prior estimate; model miscalibration is an alternative explanation.",
                    0.50D, List.of(eventId), experience.occurredAt());
            upsertGoal(GoalKind.EXPLAIN_SURPRISE, target,
                    clamp(0.35D + error * 0.45D + modelConfidence * 0.10D, 0.0D, 1.0D),
                    "Compare the prediction with the observed result and distinguish competing explanations.",
                    experience.occurredAt());
        }
        if (capability != null && capability.trials >= 3 && capability.successRate() < 0.40D) {
            upsertGoal(GoalKind.IMPROVE_CAPABILITY, action,
                    clamp(0.35D + (1.0D - capability.successRate()) * 0.40D, 0.0D, 1.0D),
                    "Repeated outcomes show that this action has not reliably achieved its expected effect.",
                    experience.occurredAt());
        }
    }

    /** Called on the subject's server tick; inference is bounded and rate-limited. */
    public synchronized void advance(long simulationTick) {
        if (lastReasoningTick != Long.MIN_VALUE && simulationTick >= lastReasoningTick
                && simulationTick - lastReasoningTick < REASONING_INTERVAL_TICKS
                && !deductionDirty) return;
        lastReasoningTick = Math.max(lastReasoningTick, simulationTick);
        if (deductionDirty) refreshDeductions(simulationTick);
        updateContradictionGoals(simulationTick);
        updateUncertaintyGoals(simulationTick);
        updateCapabilityGoals(simulationTick);
    }

    /** Deterministic entry point for evaluation and tests. */
    public synchronized void reasonNow(long simulationTick) {
        refreshDeductions(simulationTick);
        updateContradictionGoals(simulationTick);
        updateUncertaintyGoals(simulationTick);
        updateCapabilityGoals(simulationTick);
        lastReasoningTick = Math.max(lastReasoningTick, simulationTick);
    }

    /**
     * Transitive deduction uses explicit observed premises only. Inferred facts
     * are rebuilt on each pass so they cannot recursively amplify themselves.
     */
    private void refreshDeductions(long now) {
        for (BeliefState belief : beliefs.values()) belief.removeInferences();
        beliefs.values().removeIf(belief -> belief.evidence.isEmpty());

        List<WorldRelation> direct = worldRelations.values().stream()
                .filter(WorldRelation::positive).toList();
        int generated = 0;
        for (WorldRelation first : direct) {
            if (!TRANSITIVE_PREDICATES.contains(first.predicate())) continue;
            for (WorldRelation second : direct) {
                if (generated >= MAX_INFERENCES_PER_PASS) break;
                if (first == second || !first.predicate().equals(second.predicate())
                        || !first.object().equals(second.subject())
                        || first.subject().equals(second.object())) continue;
                double confidence = Math.min(first.confidence(), second.confidence()) * 0.78D;
                if (confidence < 0.52D) continue;
                String evidenceId = stableId("deduction",
                        first.evidenceId() + "|" + second.evidenceId());
                if (applyEvidence(first.subject(), first.predicate(), second.object(),
                        true, confidence, "deduction:transitivity",
                        evidenceId, now, true)) {
                    generated++;
                    addTrace("deduction", first.subject() + " " + first.predicate()
                            + " " + first.object() + " and " + second.subject() + " "
                            + second.predicate() + " " + second.object() + " support "
                            + first.subject() + " " + first.predicate() + " "
                            + second.object() + " (confidence " + format(confidence) + ").", now);
                }
            }
        }
        deductionDirty = false;
    }

    private boolean applyEvidence(String subject, String predicate, String object,
            boolean positive, double confidence, String provenance, String evidenceId,
            long occurredAt, boolean inferred) {
        String key = propositionKey(subject, predicate, object);
        BeliefState belief = beliefs.computeIfAbsent(key,
                ignored -> new BeliefState(subject, predicate, object));
        boolean added = belief.addEvidence(new Evidence(evidenceId, provenance,
                positive, evidenceQuality(confidence), occurredAt, inferred));
        if (added) {
            beliefs.remove(key);
            beliefs.put(key, belief);
            trimMap(beliefs, MAX_BELIEFS);
        }
        return added;
    }

    private void updateContradictionGoals(long now) {
        for (BeliefState belief : beliefs.values()) {
            if (!belief.isContradicted()) continue;
            String target = belief.subject + " " + belief.predicate + " " + belief.object;
            upsertGoal(GoalKind.RESOLVE_CONTRADICTION, target,
                    clamp(0.55D + Math.min(belief.supportingCount(), belief.refutingCount()) * 0.08D,
                            0.0D, 1.0D),
                    "Both supporting and refuting evidence exist; inspect their context and provenance.", now);
            String hypothesisTarget = propositionKey(belief.subject, belief.predicate, belief.object);
            proposeHypothesis(hypothesisTarget,
                    "The relation may change across unrepresented contexts.",
                    "The same proposition has received evidence in both directions.",
                    0.50D, belief.evidenceIds(), now);
            proposeHypothesis(hypothesisTarget,
                    "At least one observation may be incomplete or unreliable.",
                    "The same proposition has received evidence in both directions.",
                    0.50D, belief.evidenceIds(), now);
        }
    }

    private void updateUncertaintyGoals(long now) {
        for (BeliefState belief : beliefs.values()) {
            if (belief.evidence.size() < 2 || belief.confidence() > 0.34D
                    || belief.isContradicted()) continue;
            String target = belief.subject + " " + belief.predicate + " " + belief.object;
            upsertGoal(GoalKind.REDUCE_UNCERTAINTY, target,
                    clamp(0.30D + (1.0D - belief.confidence()) * 0.45D, 0.0D, 1.0D),
                    "The available evidence does not strongly favour either truth value.", now);
        }
    }

    private void updateCapabilityGoals(long now) {
        for (CapabilityState capability : capabilities.values()) {
            if (capability.trials < 3 || capability.successRate() >= 0.40D) continue;
            upsertGoal(GoalKind.IMPROVE_CAPABILITY, capability.action,
                    clamp(0.35D + (1.0D - capability.successRate()) * 0.40D, 0.0D, 1.0D),
                    "Repeated action outcomes show low task success or poor prediction calibration.", now);
        }
    }

    /** Adds a candidate explanation; it is not promoted to a belief without evaluation. */
    public synchronized String proposeHypothesis(String target, String proposition,
            String explanation, double priorConfidence, List<String> evidenceIds, long createdAt) {
        String normalizedTarget = term(target, "hypothesis target");
        String candidate = term(proposition, "hypothesis proposition");
        String rationale = explanation == null ? "" : explanation.strip();
        String id = stableId("hypothesis", normalizedTarget + "|" + candidate);
        HypothesisState existing = hypotheses.get(id);
        if (existing != null) {
            if (evidenceIds != null) existing.addEvidence(evidenceIds);
            return id;
        }
        HypothesisState hypothesis = new HypothesisState(id, normalizedTarget, candidate,
                rationale, clamp(priorConfidence, 0.01D, 0.99D), createdAt);
        if (evidenceIds != null) hypothesis.addEvidence(evidenceIds);
        hypotheses.put(id, hypothesis);
        trimMap(hypotheses, MAX_HYPOTHESES);
        upsertGoal(GoalKind.TEST_HYPOTHESIS, id,
                clamp(0.35D + hypothesis.posteriorConfidence() * 0.25D, 0.0D, 1.0D),
                "A possible explanation has been proposed but has not yet been tested.", createdAt);
        revision++;
        return id;
    }

    /** Changes a hypothesis only when new evidence is explicitly evaluated. */
    public synchronized HypothesisSnapshot evaluateHypothesis(String hypothesisId,
            boolean supports, double evidenceConfidence, String provenance, long occurredAt) {
        HypothesisState hypothesis = hypotheses.get(hypothesisId);
        if (hypothesis == null) return null;
        hypothesis.evaluate(supports, evidenceQuality(evidenceConfidence),
                provenance == null ? "evaluation" : provenance, occurredAt);
        hypothesis.updateStatus();
        revision++;
        addTrace("hypothesis", (supports ? "Evidence supports: " : "Evidence challenges: ")
                + hypothesis.proposition, occurredAt);
        if (hypothesis.status != HypothesisStatus.PROPOSED) {
            completeGoal(goalId(GoalKind.TEST_HYPOTHESIS, hypothesis.id),
                    "Hypothesis evaluation reached "
                            + hypothesis.status.name().toLowerCase(Locale.ROOT) + ".", occurredAt);
        }
        addReflection(new Reflection(stableId("reflection", hypothesis.id + "|" + occurredAt),
                "hypothesis", hypothesis.target, hypothesis.priorConfidence,
                hypothesis.posteriorConfidence(),
                1.0D - Math.abs(hypothesis.posteriorConfidence() - hypothesis.priorConfidence),
                "Updated hypothesis confidence using " + provenance + ".", occurredAt));
        return hypothesis.snapshot();
    }

    public synchronized boolean completeGoal(String goalId, String outcome, long occurredAt) {
        GoalState goal = goals.get(goalId);
        if (goal == null || !goal.isOpen()) return false;
        goal.status = GoalStatus.COMPLETED;
        goal.outcome = shorten(outcome == null ? "" : outcome, 256);
        goal.updatedAt = occurredAt;
        addReflection(new Reflection(stableId("goal-reflection", goal.id + "|" + occurredAt),
                "goal:" + goal.kind.name().toLowerCase(Locale.ROOT), goal.target,
                goal.priority, 1.0D, 0.0D,
                "Completed cognitive goal: " + goal.rationale + " Outcome: " + goal.outcome,
                occurredAt));
        revision++;
        return true;
    }

    private void upsertGoal(GoalKind kind, String target, double priority,
            String rationale, long createdAt) {
        String normalizedTarget = shorten(target == null ? "" : target.strip(), 240);
        if (normalizedTarget.isBlank()) return;
        String id = goalId(kind, normalizedTarget);
        GoalState existing = goals.get(id);
        if (existing != null && existing.isOpen()) {
            existing.priority = Math.max(existing.priority, clamp(priority, 0.0D, 1.0D));
            if (existing.status == GoalStatus.ADOPTED) {
                existing.rationale = shorten(existing.rationale
                        + " A matching proposal was encountered again; the subject still retains this goal.", 300);
            } else {
                existing.rationale = shorten(rationale, 300);
            }
            existing.updatedAt = Math.max(existing.updatedAt, createdAt);
            return;
        }
        goals.put(id, new GoalState(id, kind, normalizedTarget,
                clamp(priority, 0.0D, 1.0D), shorten(rationale, 300), createdAt));
        while (goals.size() > MAX_GOALS) {
            String weakest = goals.values().stream()
                    .min(Comparator.comparingInt((GoalState goal) ->
                                    goal.status == GoalStatus.ADOPTED ? 2 : goal.isOpen() ? 1 : 0)
                            .thenComparingDouble(goal -> goal.priority)
                            .thenComparingLong(goal -> goal.updatedAt))
                    .map(goal -> goal.id).orElse(null);
            if (weakest == null) break;
            goals.remove(weakest);
        }
        revision++;
    }

    private BeliefSnapshot beliefFor(String subject, String predicate, String object) {
        BeliefState belief = beliefs.get(propositionKey(subject, predicate, object));
        return belief == null ? null : belief.snapshot();
    }

    private void addReflection(Reflection reflection) {
        if (reflections.stream().anyMatch(value -> value.id().equals(reflection.id()))) return;
        reflections.addLast(reflection);
        while (reflections.size() > MAX_REFLECTIONS) reflections.removeFirst();
    }

    private void addTrace(String type, String content, long occurredAt) {
        reasoningTrace.addLast(new ReasoningStep(type, shorten(content, 400), occurredAt));
        while (reasoningTrace.size() > MAX_TRACE) reasoningTrace.removeFirst();
    }

    public synchronized BeliefSnapshot belief(String subject, String predicate, String object) {
        return beliefFor(term(subject, "subject"), term(predicate, "predicate"), term(object, "object"));
    }

    public synchronized SelfModelSnapshot selfModel() {
        Map<String, CapabilitySnapshot> copy = new LinkedHashMap<>();
        capabilities.forEach((key, value) -> copy.put(key, value.snapshot()));
        int trials = capabilities.values().stream().mapToInt(value -> value.trials).sum();
        double weightedError = capabilities.values().stream()
                .mapToDouble(value -> value.meanAbsoluteError * value.trials).sum();
        double averageError = trials == 0 ? 0.0D : weightedError / trials;
        return new SelfModelSnapshot(subjectId, copy.size(), trials, averageError, Map.copyOf(copy));
    }

    public synchronized ReasoningSnapshot snapshot() {
        List<BeliefSnapshot> beliefSnapshots = beliefs.values().stream()
                .map(BeliefState::snapshot)
                .sorted(Comparator.comparingDouble(BeliefSnapshot::confidence).reversed())
                .toList();
        List<HypothesisSnapshot> hypothesisSnapshots = hypotheses.values().stream()
                .map(HypothesisState::snapshot)
                .sorted(Comparator.comparingDouble(HypothesisSnapshot::posteriorConfidence).reversed())
                .toList();
        List<GoalSnapshot> activeGoals = goals.values().stream()
                .filter(GoalState::isOpen)
                .map(GoalState::snapshot)
                .sorted(Comparator.comparingDouble(GoalSnapshot::priority).reversed())
                .toList();
        return new ReasoningSnapshot(subjectId, beliefSnapshots.size(), worldRelations.size(),
                hypothesisSnapshots.size(), activeGoals.size(), reflections.size(), capabilities.size(),
                beliefSnapshots, hypothesisSnapshots, activeGoals, selfModel(),
                reflections.stream().map(Reflection::snapshot).toList(),
                reasoningTrace.stream().map(ReasoningStep::snapshot).toList(), revision);
    }

    /** Compact, provenance-aware context for the separate language interface. */
    public synchronized String languageContext(int maximumItems) {
        int limit = Math.max(0, Math.min(8, maximumItems));
        if (limit == 0) return "No cognitive summary requested.";
        List<BeliefSnapshot> selected = beliefs.values().stream()
                .map(BeliefState::snapshot)
                .filter(value -> value.confidence() >= 0.25D)
                .sorted(Comparator.comparingDouble(BeliefSnapshot::confidence).reversed()
                        .thenComparing(Comparator.comparingLong(BeliefSnapshot::lastUpdatedAt).reversed()))
                .limit(limit).toList();
        if (selected.isEmpty()) {
            return "No explicit world relations have been established from personal evidence yet.";
        }
        StringBuilder result = new StringBuilder();
        result.append("These are evidence-weighted beliefs, not certainties. Phrase uncertain items tentatively.\n");
        for (BeliefSnapshot belief : selected) {
            result.append("- ")
                    .append(belief.probability() >= 0.5D ? "Evidence supports: " : "Evidence challenges: ")
                    .append(belief.subject()).append(' ').append(belief.predicate()).append(' ')
                    .append(belief.object()).append(" (confidence ")
                    .append(format(belief.confidence())).append(", direct support ")
                    .append(belief.supportingEvidence()).append(", refutation ")
                    .append(belief.refutingEvidence()).append(", provenance ")
                    .append(String.join(", ", belief.provenance())).append(").\n");
        }
        return result.toString();
    }

    public synchronized String languageGoals(int maximumItems) {
        int limit = Math.max(0, Math.min(5, maximumItems));
        if (limit == 0) return "No active epistemic goals.";
        List<GoalSnapshot> selected = goals.values().stream()
                .filter(GoalState::isOpen)
                .map(GoalState::snapshot)
                .sorted(Comparator.comparingDouble(GoalSnapshot::priority).reversed())
                .limit(limit).toList();
        if (selected.isEmpty()) return "No active cognitive goal or intention is currently prioritized.";
        StringBuilder result = new StringBuilder();
        for (GoalSnapshot goal : selected) {
            result.append("- ").append(goal.kind().name().toLowerCase(Locale.ROOT))
                    .append(": ").append(goal.target());
            if (goal.status() == GoalStatus.ADOPTED) result.append(" [adopted as a personal goal]");
            result.append(" (").append(goal.rationale()).append(")\n");
        }
        return result.toString();
    }

    /**
     * The language faculty receives at most two exact review targets per turn.
     * Runtime review may use either of those visible high-priority intentions.
     */
    private boolean isVisibleProposedIntention(GoalState candidate) {
        return goals.values().stream()
                .filter(goal -> goal.kind == GoalKind.CONSIDER_PROPOSED_INTENTION && goal.isOpen())
                .sorted(Comparator.comparingDouble((GoalState goal) -> goal.priority).reversed()
                        .thenComparing(Comparator.comparingLong((GoalState goal) -> goal.updatedAt).reversed()))
                .limit(2)
                .anyMatch(goal -> goal.id.equals(candidate.id));
    }

    public synchronized boolean hasReviewableIntentions() {
        return goals.values().stream()
                .anyMatch(goal -> goal.kind == GoalKind.CONSIDER_PROPOSED_INTENTION && goal.isOpen());
    }

    /** Compact list of the subject's own intention proposals that may be reviewed. */
    public synchronized String languageIntentContext(int maximumItems) {
        int limit = Math.max(0, Math.min(4, maximumItems));
        List<GoalSnapshot> selected = goals.values().stream()
                .filter(goal -> goal.kind == GoalKind.CONSIDER_PROPOSED_INTENTION && goal.isOpen())
                .map(GoalState::snapshot)
                .sorted(Comparator.comparingDouble(GoalSnapshot::priority).reversed()
                        .thenComparing(Comparator.comparingLong(GoalSnapshot::updatedAt).reversed()))
                .limit(limit)
                .toList();
        if (selected.isEmpty()) return "No proposed intentions are currently awaiting review.";
        StringBuilder result = new StringBuilder();
        for (GoalSnapshot goal : selected) {
            if (!result.isEmpty()) result.append(" | ");
            result.append("- status=")
                    .append(goal.status() == GoalStatus.ADOPTED ? "ADOPTED" : "CONSIDERED")
                    .append("; intention=")
                    .append(goal.target());
        }
        return result.toString();
    }

    /**
     * Returns the highest-priority goals that are still open for attention.
     * Adopted intentions remain eligible until they are completed or abandoned.
     */
    public synchronized List<GoalSnapshot> prioritizedGoals(int maximumItems) {
        int limit = Math.max(0, Math.min(4, maximumItems));
        if (limit == 0) return List.of();
        return goals.values().stream()
                .filter(GoalState::isOpen)
                .map(GoalState::snapshot)
                .sorted(Comparator.comparingDouble(GoalSnapshot::priority).reversed()
                        .thenComparing(Comparator.comparingLong(GoalSnapshot::updatedAt).reversed()))
                .limit(limit)
                .toList();
    }

    public UUID subjectId() { return subjectId; }

    public synchronized CompoundTag save() {
        CompoundTag root = new CompoundTag();
        root.putInt("schema", 1);
        root.putUUID("subjectId", subjectId);
        root.putLong("lastReasoningTick", lastReasoningTick);
        root.putLong("revision", revision);

        ListTag relationList = new ListTag();
        for (WorldRelation relation : worldRelations.values()) {
            CompoundTag item = new CompoundTag();
            item.putString("subject", relation.subject());
            item.putString("predicate", relation.predicate());
            item.putString("object", relation.object());
            item.putBoolean("positive", relation.positive());
            item.putDouble("confidence", relation.confidence());
            item.putString("provenance", relation.provenance());
            item.putString("evidenceId", relation.evidenceId());
            item.putLong("occurredAt", relation.occurredAt());
            relationList.add(item);
        }
        root.put("worldRelations", relationList);

        ListTag beliefList = new ListTag();
        for (BeliefState belief : beliefs.values()) {
            CompoundTag item = new CompoundTag();
            item.putString("subject", belief.subject);
            item.putString("predicate", belief.predicate);
            item.putString("object", belief.object);
            ListTag evidenceList = new ListTag();
            for (Evidence evidence : belief.evidence) {
                CompoundTag evidenceTag = new CompoundTag();
                evidenceTag.putString("id", evidence.id());
                evidenceTag.putString("provenance", evidence.provenance());
                evidenceTag.putBoolean("positive", evidence.positive());
                evidenceTag.putDouble("confidence", evidence.confidence());
                evidenceTag.putLong("occurredAt", evidence.occurredAt());
                evidenceTag.putBoolean("inferred", evidence.inferred());
                evidenceList.add(evidenceTag);
            }
            item.put("evidence", evidenceList);
            beliefList.add(item);
        }
        root.put("beliefs", beliefList);

        ListTag hypothesisList = new ListTag();
        for (HypothesisState hypothesis : hypotheses.values()) {
            CompoundTag item = new CompoundTag();
            item.putString("id", hypothesis.id);
            item.putString("target", hypothesis.target);
            item.putString("proposition", hypothesis.proposition);
            item.putString("explanation", hypothesis.explanation);
            item.putDouble("priorConfidence", hypothesis.priorConfidence);
            item.putInt("supportingTests", hypothesis.supportingTests);
            item.putInt("refutingTests", hypothesis.refutingTests);
            item.putDouble("supportWeight", hypothesis.supportWeight);
            item.putDouble("refuteWeight", hypothesis.refuteWeight);
            item.putString("status", hypothesis.status.name());
            item.putLong("createdAt", hypothesis.createdAt);
            ListTag sources = new ListTag();
            for (String source : hypothesis.evidenceIds) {
                CompoundTag sourceTag = new CompoundTag();
                sourceTag.putString("id", source);
                sources.add(sourceTag);
            }
            item.put("evidenceIds", sources);
            hypothesisList.add(item);
        }
        root.put("hypotheses", hypothesisList);

        ListTag goalList = new ListTag();
        for (GoalState goal : goals.values()) {
            CompoundTag item = new CompoundTag();
            item.putString("id", goal.id);
            item.putString("kind", goal.kind.name());
            item.putString("target", goal.target);
            item.putDouble("priority", goal.priority);
            item.putString("rationale", goal.rationale);
            item.putString("status", goal.status.name());
            item.putString("outcome", goal.outcome);
            item.putLong("createdAt", goal.createdAt);
            item.putLong("updatedAt", goal.updatedAt);
            goalList.add(item);
        }
        root.put("goals", goalList);

        ListTag capabilityList = new ListTag();
        for (CapabilityState capability : capabilities.values()) {
            CompoundTag item = new CompoundTag();
            item.putString("action", capability.action);
            item.putInt("trials", capability.trials);
            item.putInt("successfulTrials", capability.successfulTrials);
            item.putDouble("meanExpected", capability.meanExpected);
            item.putDouble("meanObserved", capability.meanObserved);
            item.putDouble("meanAbsoluteError", capability.meanAbsoluteError);
            item.putLong("lastObservedAt", capability.lastObservedAt);
            capabilityList.add(item);
        }
        root.put("capabilities", capabilityList);

        ListTag reflectionList = new ListTag();
        for (Reflection reflection : reflections) {
            CompoundTag item = new CompoundTag();
            item.putString("id", reflection.id());
            item.putString("action", reflection.action());
            item.putString("context", reflection.context());
            item.putDouble("predicted", reflection.predicted());
            item.putDouble("observed", reflection.observed());
            item.putDouble("error", reflection.error());
            item.putString("summary", reflection.summary());
            item.putLong("occurredAt", reflection.occurredAt());
            reflectionList.add(item);
        }
        root.put("reflections", reflectionList);

        ListTag traceList = new ListTag();
        for (ReasoningStep step : reasoningTrace) {
            CompoundTag item = new CompoundTag();
            item.putString("type", step.type());
            item.putString("content", step.content());
            item.putLong("occurredAt", step.occurredAt());
            traceList.add(item);
        }
        root.put("reasoningTrace", traceList);
        return root;
    }

    public static PACReasoningCore load(CompoundTag root, UUID subjectId) {
        return load(root, subjectId, null);
    }

    /**
     * Restores cognitive state and migrates legacy surface positions to the
     * dimension where this subject is being loaded.
     */
    public static PACReasoningCore load(
            CompoundTag root, UUID subjectId, String currentDimension
    ) {
        PACReasoningCore core = new PACReasoningCore(subjectId);
        if (root == null || root.isEmpty()) return core;
        core.lastReasoningTick = root.getLong("lastReasoningTick");
        core.revision = root.getLong("revision");

        ListTag relations = root.getList("worldRelations", Tag.TAG_COMPOUND);
        for (int i = 0; i < relations.size() && core.worldRelations.size() < MAX_WORLD_RELATIONS; i++) {
            CompoundTag item = relations.getCompound(i);
            String savedSubject = item.getString("subject");
            String s = namespaceLegacySurfaceSubject(savedSubject, currentDimension);
            String p = item.getString("predicate");
            String o = item.getString("object");
            if (s.isBlank() || p.isBlank() || o.isBlank()) continue;
            WorldRelation relation = new WorldRelation(s, p, o, item.getBoolean("positive"),
                    evidenceQuality(item.getDouble("confidence")), item.getString("provenance"),
                    item.getString("evidenceId"), item.getLong("occurredAt"));
            String relationKey = propositionKey(s, p, o) + "|" + relation.positive();
            WorldRelation existing = core.worldRelations.get(relationKey);
            if (existing == null || relation.occurredAt() >= existing.occurredAt()) {
                core.worldRelations.put(relationKey, relation);
            }
        }

        ListTag beliefList = root.getList("beliefs", Tag.TAG_COMPOUND);
        for (int i = 0; i < beliefList.size() && core.beliefs.size() < MAX_BELIEFS; i++) {
            CompoundTag item = beliefList.getCompound(i);
            String s = namespaceLegacySurfaceSubject(item.getString("subject"), currentDimension);
            String p = item.getString("predicate");
            String o = item.getString("object");
            if (s.isBlank() || p.isBlank() || o.isBlank()) continue;
            String beliefKey = propositionKey(s, p, o);
            BeliefState belief = core.beliefs.computeIfAbsent(
                    beliefKey, ignored -> new BeliefState(s, p, o));
            ListTag evidenceList = item.getList("evidence", Tag.TAG_COMPOUND);
            for (int j = 0; j < evidenceList.size(); j++) {
                CompoundTag evidence = evidenceList.getCompound(j);
                String evidenceId = evidence.getString("id");
                if (evidenceId.isBlank()) continue;
                belief.addEvidence(new Evidence(evidenceId, evidence.getString("provenance"),
                        evidence.getBoolean("positive"), evidenceQuality(evidence.getDouble("confidence")),
                        evidence.getLong("occurredAt"), evidence.getBoolean("inferred")));
            }
            if (belief.evidence.isEmpty()) core.beliefs.remove(beliefKey);
        }

        ListTag hypothesisList = root.getList("hypotheses", Tag.TAG_COMPOUND);
        for (int i = 0; i < hypothesisList.size() && core.hypotheses.size() < MAX_HYPOTHESES; i++) {
            CompoundTag item = hypothesisList.getCompound(i);
            String id = item.getString("id");
            if (id.isBlank()) continue;
            HypothesisState state = new HypothesisState(id, item.getString("target"),
                    item.getString("proposition"), item.getString("explanation"),
                    item.getDouble("priorConfidence"), item.getLong("createdAt"));
            state.supportingTests = Math.max(0, item.getInt("supportingTests"));
            state.refutingTests = Math.max(0, item.getInt("refutingTests"));
            state.supportWeight = Math.max(0.0D, item.getDouble("supportWeight"));
            state.refuteWeight = Math.max(0.0D, item.getDouble("refuteWeight"));
            state.status = parseEnum(HypothesisStatus.class, item.getString("status"),
                    HypothesisStatus.PROPOSED);
            ListTag sources = item.getList("evidenceIds", Tag.TAG_COMPOUND);
            for (int j = 0; j < sources.size(); j++) {
                String value = sources.getCompound(j).getString("id");
                if (!value.isBlank()) state.evidenceIds.add(value);
            }
            core.hypotheses.put(id, state);
        }

        ListTag goalList = root.getList("goals", Tag.TAG_COMPOUND);
        for (int i = 0; i < goalList.size() && core.goals.size() < MAX_GOALS; i++) {
            CompoundTag item = goalList.getCompound(i);
            String id = item.getString("id");
            if (id.isBlank()) continue;
            GoalState goal = new GoalState(id,
                    parseEnum(GoalKind.class, item.getString("kind"), GoalKind.REDUCE_UNCERTAINTY),
                    item.getString("target"), item.getDouble("priority"),
                    item.getString("rationale"), item.getLong("createdAt"));
            goal.status = parseEnum(GoalStatus.class, item.getString("status"), GoalStatus.ACTIVE);
            goal.outcome = item.getString("outcome");
            goal.updatedAt = item.getLong("updatedAt");
            core.goals.put(id, goal);
        }

        ListTag capabilityList = root.getList("capabilities", Tag.TAG_COMPOUND);
        for (int i = 0; i < capabilityList.size(); i++) {
            CompoundTag item = capabilityList.getCompound(i);
            String action = item.getString("action");
            if (action.isBlank()) continue;
            CapabilityState state = new CapabilityState(action);
            state.trials = Math.max(0, item.getInt("trials"));
            state.successfulTrials = Math.max(0, item.getInt("successfulTrials"));
            state.meanExpected = item.getDouble("meanExpected");
            state.meanObserved = item.getDouble("meanObserved");
            state.meanAbsoluteError = item.getDouble("meanAbsoluteError");
            state.lastObservedAt = item.getLong("lastObservedAt");
            core.capabilities.put(action, state);
        }

        ListTag reflectionList = root.getList("reflections", Tag.TAG_COMPOUND);
        for (int i = 0; i < reflectionList.size() && core.reflections.size() < MAX_REFLECTIONS; i++) {
            CompoundTag item = reflectionList.getCompound(i);
            core.reflections.addLast(new Reflection(item.getString("id"), item.getString("action"),
                    item.getString("context"), item.getDouble("predicted"), item.getDouble("observed"),
                    item.getDouble("error"), item.getString("summary"), item.getLong("occurredAt")));
        }

        ListTag traceList = root.getList("reasoningTrace", Tag.TAG_COMPOUND);
        for (int i = 0; i < traceList.size() && core.reasoningTrace.size() < MAX_TRACE; i++) {
            CompoundTag item = traceList.getCompound(i);
            core.reasoningTrace.addLast(new ReasoningStep(item.getString("type"),
                    item.getString("content"), item.getLong("occurredAt")));
        }
        core.deductionDirty = true;
        return core;
    }

    private static ActionContext parseActionContext(String concept) {
        if (concept != null && concept.startsWith("intervention:")) {
            String remainder = concept.substring("intervention:".length());
            int split = remainder.indexOf(':');
            if (split > 0 && split < remainder.length() - 1) {
                return new ActionContext(remainder.substring(0, split), remainder.substring(split + 1));
            }
            return new ActionContext(remainder.isBlank() ? "unknown_action" : remainder, "unknown_context");
        }
        if (concept != null && concept.startsWith("control:no_action:")) {
            return new ActionContext("no_action_control", concept.substring("control:no_action:".length()));
        }
        return new ActionContext("unknown_action", "unspecified_context");
    }

    private static String goalId(GoalKind kind, String target) {
        return stableId("goal", kind.name() + "|" + target.strip().toLowerCase(Locale.ROOT));
    }

    /**
     * Legacy PAC surface subjects were stored as "surface:<packed position>".
     * The dimension-qualified format is "surface:<dimension>|<packed position>".
     */
    static String namespaceLegacySurfaceSubject(String subject, String currentDimension) {
        if (subject == null || !subject.startsWith("surface:")
                || currentDimension == null || currentDimension.isBlank()) {
            return subject;
        }
        String packedPosition = subject.substring("surface:".length()).strip();
        if (packedPosition.isEmpty() || packedPosition.contains("|")) return subject;
        try {
            long position = Long.parseLong(packedPosition);
            return "surface:" + currentDimension.strip() + "|"
                    + Long.toUnsignedString(position);
        } catch (NumberFormatException notLegacyPackedPosition) {
            return subject;
        }
    }

    private static String propositionKey(String subject, String predicate, String object) {
        return subject.toLowerCase(Locale.ROOT) + "\u001f"
                + predicate.toLowerCase(Locale.ROOT) + "\u001f"
                + object.toLowerCase(Locale.ROOT);
    }

    private static String stableId(String namespace, String value) {
        return UUID.nameUUIDFromBytes((namespace + "|" + value).getBytes(StandardCharsets.UTF_8)).toString();
    }

    private static String term(String value, String name) {
        if (value == null || value.isBlank()) throw new IllegalArgumentException(name + " must not be blank");
        String result = value.strip();
        if (result.length() > 256) throw new IllegalArgumentException(name + " exceeds 256 characters");
        return result;
    }

    private static String shorten(String value, int maximum) {
        if (value == null) return "";
        String clean = value.replace('\n', ' ').replace('\r', ' ').strip();
        return clean.length() <= maximum ? clean
                : clean.substring(0, Math.max(0, maximum - 3)) + "...";
    }

    private static double evidenceQuality(double value) {
        return clamp(Double.isFinite(value) ? value : 0.5D, 0.50D, 0.999D);
    }

    private static double clamp(double value, double minimum, double maximum) {
        if (!Double.isFinite(value)) return minimum;
        return Math.max(minimum, Math.min(maximum, value));
    }

    private static String format(double value) {
        return String.format(Locale.ROOT, "%.2f", value);
    }

    private static <T> void trimMap(LinkedHashMap<String, T> map, int maximum) {
        while (map.size() > maximum) map.remove(map.keySet().iterator().next());
    }

    private static <E extends Enum<E>> E parseEnum(Class<E> type, String value, E fallback) {
        try {
            return Enum.valueOf(type, value);
        } catch (RuntimeException ignored) {
            return fallback;
        }
    }

    public enum GoalKind {
        UNDERSTAND_NOVEL_EXPERIENCE, RESOLVE_CONTRADICTION, EXPLAIN_SURPRISE,
        TEST_HYPOTHESIS, REDUCE_UNCERTAINTY, IMPROVE_CAPABILITY,
        CONSIDER_PROPOSED_INTENTION
    }
    public enum GoalStatus { ACTIVE, ADOPTED, COMPLETED, ABANDONED }
    public enum IntentionReviewDecision { NONE, PROPOSE, ADOPT, ABANDON, REVISE }
    public enum HypothesisStatus { PROPOSED, SUPPORTED, REFUTED, INCONCLUSIVE }

    public record BeliefSnapshot(String subject, String predicate, String object,
            double probability, double confidence, int supportingEvidence,
            int refutingEvidence, int inferredEvidence, long lastUpdatedAt,
            boolean contradicted, List<String> provenance) {
        public BeliefSnapshot { provenance = List.copyOf(provenance); }
    }
    public record HypothesisSnapshot(String id, String target, String proposition,
            String explanation, double priorConfidence, double posteriorConfidence,
            int supportingTests, int refutingTests, HypothesisStatus status,
            List<String> evidenceIds, long createdAt) {
        public HypothesisSnapshot { evidenceIds = List.copyOf(evidenceIds); }
    }
    public record GoalSnapshot(String id, GoalKind kind, String target, double priority,
            String rationale, GoalStatus status, String outcome, long createdAt, long updatedAt) { }
    public record CapabilitySnapshot(String action, int trials, double successRate,
            double meanExpectedEffect, double meanObservedEffect,
            double meanAbsolutePredictionError, double confidence, long lastObservedAt) { }
    public record SelfModelSnapshot(UUID subjectId, int distinctCapabilities,
            int totalActionTrials, double meanAbsolutePredictionError,
            Map<String, CapabilitySnapshot> capabilities) {
        public SelfModelSnapshot { capabilities = Map.copyOf(capabilities); }
    }
    public record ReflectionSnapshot(String id, String action, String context,
            double predicted, double observed, double absoluteError, String summary, long occurredAt) { }
    public record ReasoningStepSnapshot(String type, String content, long occurredAt) { }
    public record ReasoningSnapshot(UUID subjectId, int beliefCount, int worldRelationCount,
            int hypothesisCount, int activeGoalCount, int reflectionCount, int capabilityCount,
            List<BeliefSnapshot> beliefs, List<HypothesisSnapshot> hypotheses,
            List<GoalSnapshot> activeGoals, SelfModelSnapshot selfModel,
            List<ReflectionSnapshot> recentReflections,
            List<ReasoningStepSnapshot> reasoningTrace, long revision) {
        public ReasoningSnapshot {
            beliefs = List.copyOf(beliefs);
            hypotheses = List.copyOf(hypotheses);
            activeGoals = List.copyOf(activeGoals);
            recentReflections = List.copyOf(recentReflections);
            reasoningTrace = List.copyOf(reasoningTrace);
        }
    }

    private record Evidence(String id, String provenance, boolean positive,
            double confidence, long occurredAt, boolean inferred) { }
    private record WorldRelation(String subject, String predicate, String object,
            boolean positive, double confidence, String provenance,
            String evidenceId, long occurredAt) { }
    private record ActionContext(String action, String context) { }
    private record Reflection(String id, String action, String context, double predicted,
            double observed, double error, String summary, long occurredAt) {
        private ReflectionSnapshot snapshot() {
            return new ReflectionSnapshot(id, action, context, predicted, observed, error, summary, occurredAt);
        }
    }
    private record ReasoningStep(String type, String content, long occurredAt) {
        private ReasoningStepSnapshot snapshot() {
            return new ReasoningStepSnapshot(type, content, occurredAt);
        }
    }

    private static final class BeliefState {
        private final String subject;
        private final String predicate;
        private final String object;
        private final List<Evidence> evidence = new ArrayList<>();

        private BeliefState(String subject, String predicate, String object) {
            this.subject = subject;
            this.predicate = predicate;
            this.object = object;
        }
        private boolean addEvidence(Evidence incoming) {
            if (evidence.stream().anyMatch(value -> value.id().equals(incoming.id()))) return false;
            evidence.add(incoming);
            while (evidence.size() > MAX_EVIDENCE_PER_BELIEF) evidence.remove(0);
            return true;
        }
        private void removeInferences() { evidence.removeIf(Evidence::inferred); }
        private double logOdds() {
            double result = 0.0D;
            for (Evidence item : evidence) {
                double p = evidenceQuality(item.confidence());
                double weight = Math.log(p / (1.0D - p));
                result += item.positive() ? weight : -weight;
            }
            return clamp(result, -8.0D, 8.0D);
        }
        private double probability() { return 1.0D / (1.0D + Math.exp(-logOdds())); }
        private double confidence() { return Math.abs(probability() - 0.5D) * 2.0D; }
        private int supportingCount() {
            return (int) evidence.stream().filter(value -> value.positive() && !value.inferred()).count();
        }
        private int refutingCount() {
            return (int) evidence.stream().filter(value -> !value.positive() && !value.inferred()).count();
        }
        private boolean isContradicted() { return supportingCount() > 0 && refutingCount() > 0; }
        private BeliefSnapshot snapshot() {
            List<String> sources = evidence.stream().map(Evidence::provenance).distinct().limit(8).toList();
            int inferred = (int) evidence.stream().filter(Evidence::inferred).count();
            long latest = evidence.stream().mapToLong(Evidence::occurredAt).max().orElse(0L);
            return new BeliefSnapshot(subject, predicate, object, probability(), confidence(),
                    supportingCount(), refutingCount(), inferred, latest, isContradicted(), sources);
        }
        private List<String> evidenceIds() {
            return evidence.stream().map(Evidence::id).distinct().limit(16).toList();
        }
    }

    private static final class HypothesisState {
        private final String id;
        private final String target;
        private final String proposition;
        private final String explanation;
        private final double priorConfidence;
        private final long createdAt;
        private final List<String> evidenceIds = new ArrayList<>();
        private int supportingTests;
        private int refutingTests;
        private double supportWeight;
        private double refuteWeight;
        private HypothesisStatus status = HypothesisStatus.PROPOSED;

        private HypothesisState(String id, String target, String proposition, String explanation,
                double priorConfidence, long createdAt) {
            this.id = id; this.target = target; this.proposition = proposition;
            this.explanation = explanation; this.priorConfidence = clamp(priorConfidence, 0.01D, 0.99D);
            this.createdAt = createdAt;
        }
        private void addEvidence(List<String> ids) {
            for (String value : ids) {
                if (value != null && !value.isBlank() && !evidenceIds.contains(value)
                        && evidenceIds.size() < 16) evidenceIds.add(value);
            }
        }
        private void evaluate(boolean supports, double confidence, String provenance, long at) {
            double evidenceWeight = Math.log(confidence / (1.0D - confidence));
            if (supports) {
                supportingTests++;
                supportWeight += evidenceWeight;
            } else {
                refutingTests++;
                refuteWeight += evidenceWeight;
            }
            addEvidence(List.of(provenance + "@" + at + "#" + format(confidence)));
        }
        private double posteriorConfidence() {
            double priorLogOdds = Math.log(priorConfidence / (1.0D - priorConfidence));
            double logOdds = clamp(priorLogOdds + supportWeight - refuteWeight, -12.0D, 12.0D);
            return 1.0D / (1.0D + Math.exp(-logOdds));
        }
        private void updateStatus() {
            int total = supportingTests + refutingTests;
            if (total < 3) return;
            double posterior = posteriorConfidence();
            if (posterior >= 0.75D) status = HypothesisStatus.SUPPORTED;
            else if (posterior <= 0.25D) status = HypothesisStatus.REFUTED;
            else if (total >= 6) status = HypothesisStatus.INCONCLUSIVE;
        }
        private HypothesisSnapshot snapshot() {
            return new HypothesisSnapshot(id, target, proposition, explanation,
                    priorConfidence, posteriorConfidence(), supportingTests, refutingTests,
                    status, evidenceIds, createdAt);
        }
    }

    private static final class GoalState {
        private final String id;
        private final GoalKind kind;
        private final String target;
        private double priority;
        private String rationale;
        private GoalStatus status = GoalStatus.ACTIVE;
        private String outcome = "";
        private final long createdAt;
        private long updatedAt;
        private GoalState(String id, GoalKind kind, String target, double priority,
                String rationale, long createdAt) {
            this.id = id; this.kind = kind; this.target = target; this.priority = priority;
            this.rationale = rationale; this.createdAt = createdAt; this.updatedAt = createdAt;
        }
        private boolean isOpen() {
            return status == GoalStatus.ACTIVE || status == GoalStatus.ADOPTED;
        }
        private GoalSnapshot snapshot() {
            return new GoalSnapshot(id, kind, target, priority, rationale, status,
                    outcome, createdAt, updatedAt);
        }
    }

    private static final class CapabilityState {
        private final String action;
        private int trials;
        private int successfulTrials;
        private double meanExpected;
        private double meanObserved;
        private double meanAbsoluteError;
        private long lastObservedAt;
        private CapabilityState(String action) { this.action = action; }
        private void observe(double expected, double observed, double error, long at) {
            trials++;
            if (observed > 0.05D) successfulTrials++;
            meanExpected += (expected - meanExpected) / trials;
            meanObserved += (observed - meanObserved) / trials;
            meanAbsoluteError += (error - meanAbsoluteError) / trials;
            lastObservedAt = Math.max(lastObservedAt, at);
        }
        private double successRate() {
            return trials == 0 ? 0.0D : successfulTrials / (double) trials;
        }
        private CapabilitySnapshot snapshot() {
            double confidence = trials == 0 ? 0.0D
                    : (trials / (trials + 4.0D)) * (1.0D - Math.min(1.0D, meanAbsoluteError));
            return new CapabilitySnapshot(action, trials, successRate(), meanExpected,
                    meanObserved, meanAbsoluteError, clamp(confidence, 0.0D, 1.0D), lastObservedAt);
        }
    }
}
