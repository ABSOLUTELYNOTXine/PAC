# Terminal death and Limbo

## Rule

A subject's life in the ordinary Minecraft world ends irreversibly. It does not respawn into that world, and no replacement copy inherits its identity or memories.

## Limbo continuity

The intended Limbo is a continuing afterlife space, not a frozen archive. After transfer, the same subject keeps its identity, autobiographical memory and cognitive continuity. It can move, perceive, speak with other Limbo residents and continue its internal activity. It cannot return to the ordinary world.

This is a deliberate separation:
- Living-world life has ended.
- Limbo cognition remains active.
- The subject is no longer a living member of its former tribe in the ordinary world.
- There is no respawn, reset, duplicate or return route.

Other living subjects do not receive a global omniscient "everyone died" notification. They learn about losses through direct observation, communication, or later evidence available to them.

## Current implementation gap

The current code is only an early placeholder and does not yet satisfy this intended behaviour. PACDimensions.transferTerminalShell currently disables mob AI, gravity and movement; the flat Limbo generator has no floor. This would leave a terminal statue, not a continuing Limbo resident.

The next lifecycle revision must distinguish "cannot return to the living world" from "cannot think or act". The terminal flag must prevent return/respawn while allowing the Limbo subject's cognitive and physical runtime to continue.

## Limbo geometry

See BODY_PERCEPTION_AND_ACTION.md and LIMBO_WORLD.md for the player-equivalent body, floor, bounded-world and perception rules.

## Failure policy

If the Limbo dimension is unavailable or transfer fails, PAC must not silently duplicate the subject or claim the transition succeeded. Failure must be logged and leave a recoverable terminal record for diagnosis.
