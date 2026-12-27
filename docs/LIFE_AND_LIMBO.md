# Terminal death and Limbo

## Rule

A subject's life in the ordinary Minecraft world ends irreversibly. It does not respawn into that world, and no replacement copy inherits its identity or memories.

The transfer must happen before lethal damage is applied. The current integration intercepts the mitigated lethal hit in Forge's living-hurt phase, transfers the still-living entity, then cancels that hit. A death-event callback is too late to be the primary transfer point.

## Limbo continuity

After transfer, the same subject keeps its identity, autobiographical memory, inventory and cognitive state. It remains an active entity: movement, perception, local dialogue and peer interaction continue inside Limbo.

The terminal marker prevents return to living dimensions. It does not disable AI, gravity, movement or speech.

## Protection

PAC subjects in Limbo are invulnerable to ordinary damage. The server reasserts the protection while they tick and cancels an unexpected death event as a final safeguard. The /kill command is the intentional administrative exception.

## Failure policy

If the Limbo dimension cannot be obtained or the entity transfer fails, the lethal hit is allowed to proceed once. The handler must not restore one health point and retry every tick, because that creates an effectively immortal subject and floods the log.

A transfer failure is currently recorded in the entity's transient persistent data and logged. A separate world-persistent death-failure ledger remains future work; do not describe that ledger as implemented until it exists.

## Verification status

The death-transfer policy has unit tests for lethal, non-lethal, terminal and Limbo cases. Runtime verification is still required for a real lethal hit, successful transfer, Limbo protection, save/reload continuity and administrative removal.
