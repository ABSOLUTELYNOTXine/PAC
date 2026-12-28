# PAC cognitive architecture — prototype 0.1

## Core shape

The prototype uses an interacting cognitive substrate rather than a central goal executor.

1. Persistent subject identity keeps one history attached to one subject.
2. Autobiographical memory stores typed events from that subject's own perspective.
3. World and social models retain local beliefs and relationships acquired through observation.
4. Affect changes slowly as a result of interactions and remembered events.
5. Global workspace holds a small, competing set of currently relevant contents.
6. External interfaces convert world observations into experiences and selected intentions into Minecraft actions or speech.

The workspace is not a boss that tells every module what to do. It is a limited shared space in which currently salient content can be made available to several processes. This is inspired by Global Workspace approaches, but is not a faithful neuroscience model and does not establish consciousness.

## No goal-object architecture

There are no Goal1/Goal2, profession or task-tree classes in the cognitive core. Events alter ongoing state. Information competes for attention. Future action proposals must be generated from current context and affordances, remain revisable, and not become a permanent queue of commands.

## Processing timescales

The first live prototype uses Minecraft game ticks as its shared event-time coordinate for experiences, relationships, workspace entries and action outcomes. Affect and workspace activation still decay according to elapsed simulation seconds. The mind synchronizes its clock against the authoritative world game time, and legacy millisecond clocks are migrated to ticks on load. Deep reflection should be event-triggered or scheduled at a slower rate, not needlessly run every tick.

## Prototype limitations

The current code is a substrate, not a complete acting creature. It now has an initial subject-owned intention arbiter and direct motor controller. The controller chooses only among currently perceived affordances and uses direct MoveControl commands; it does not query vanilla pathfinding for hidden route knowledge. Its hand-authored candidate scoring is only a temporary baseline and is not PACBrain-driven action selection.

The 128-feature Minecraft sensory adapter, PACBrain inference in the Forge runtime, learned candidate-action selection, compositional semantic language, abstraction/concept learning and generational culture remain unfinished. The embodied motor now uses a player-baseline walk speed and Minecraft's built-in sprint modifier; pace selection is context-sensitive rather than a separate hard-coded multiplier for each intention. The dialogue prototype can retrieve past speaker-specific utterances and recent visually perceived surface categories, but does not yet understand open-ended language. Those are explicit future layers, not silently simulated by placeholder goals.
