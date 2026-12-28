# PAC Reasoning Core

## Purpose

The reasoning core is an individually persistent cognitive subsystem owned by one PAC subject. It is not the movement controller, not the local language model and not a claim of subjective consciousness.

The intended cycle is:

1. Experience enters autobiographical memory with its original event type and timestamp.
2. Perception adapters submit explicit, grounded relations with confidence and provenance.
3. The belief system accumulates supporting and refuting evidence without erasing contradictions.
4. The reasoner derives bounded consequences from explicit premises and records each deduction.
5. Prediction errors produce reflections and competing explanatory hypotheses.
6. The goal system creates epistemic goals from novelty, contradictions, uncertainty and repeated capability failures.
7. Later evidence evaluates hypotheses and can complete cognitive goals.
8. Updated self, world and belief state is persisted with the subject.

## Subsystems

### Self model

The self model maintains per-action trial counts, observed progress rate, mean expected effect, mean observed effect and prediction error. Confidence is reduced when evidence is sparse or outcomes are poorly calibrated. These are operational estimates, not an exhaustive model of identity or ability.

### World model

The world model stores explicit subject-predicate-object relations. Each relation includes polarity, evidence confidence, provenance and simulation tick. The first Minecraft integration records materials of surfaces that already passed visual-ray and line-of-sight checks. The core does not query hidden world state.

### Belief system

Beliefs are weighted by accumulated evidence. Positive and negative observations are preserved separately, and every evidence item keeps its provenance. Repeated identical evidence IDs are ignored. Contradictory evidence is surfaced as a conflict rather than silently overwritten.

### Reasoner

The first deductive rule is transitivity for is_a, part_of and located_in. Only explicit observed premises are used, and inferred evidence is rebuilt from those premises rather than recursively feeding on earlier deductions. High prediction error also creates competing, testable explanations. This is a bounded symbolic reasoner, not a general theorem prover or complete causal-discovery engine.

### Goal system

Goals are cognitive questions such as understanding a novel event, resolving a contradiction, explaining a surprising outcome, testing a hypothesis, reducing uncertainty or improving a repeatedly unsuccessful capability. They are not motor commands and do not directly move the entity.

### Reflection and learning

Action expectations are compared with observed outcomes. The mismatch is stored as a reflection, updates the self-capability estimate and may create explanatory hypotheses. Hypotheses change status only after evidence is evaluated; a proposed explanation is not automatically promoted into a belief.

## Persistence and limits

The core stores beliefs, direct world relations, evidence provenance, hypotheses, goals, capability estimates, reflections and a bounded reasoning trace in the subject's NBT. Its internal schema is versioned independently from the enclosing mind schema.

The current perception integration is deliberately narrow. Only explicit relations supplied by adapters become world facts. Natural-language messages remain communication experiences; arbitrary text is not parsed into trusted facts. Language generation receives a compact evidence summary and active cognitive questions, but remains a separate communication interface.

The implementation has bounded symbolic inference and evidence management. It does not yet provide broad semantic grounding, robust multi-step planning, open-domain causal discovery, autonomous scientific experimentation or demonstrated subjective experience. Those require separate mechanisms and evaluation.
