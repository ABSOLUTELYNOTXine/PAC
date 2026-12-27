# Terminal death and Limbo

## Rule

PAC subjects do not respawn. A terminal death permanently ends that subject's active life. Identity and memory may be retained as records, but they are never attached to a newly spawned living copy.

## Limbo

The data pack defines pac:limbo as an empty void dimension. The current Forge death adapter only handles entities explicitly marked with persistent NBT boolean pac_subject=true. It cancels their ordinary death, disables their AI and physics, marks them terminal, and transfers the inert shell to Limbo.

The shell is an archival presence, not a living respawn. No code path returns it to the overworld or restores its agency. A future subject entity must persist its lifecycle and mind archive alongside the terminal marker.

## Failure policy

If the Limbo dimension is unavailable, the adapter logs an error and allows normal Minecraft death rather than silently creating an active duplicate or pretending that transfer succeeded. Transfer failure after cancellation leaves a terminal, inert entity and is logged for investigation.
