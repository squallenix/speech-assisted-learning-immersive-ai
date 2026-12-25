# Checkpointing Overview (Synthetic Test Fixture)

Checkpointing in a stateful graph runtime persists graph execution state at super-step boundaries.
A vector database is not required for checkpointing; lightweight key-value or SQLite checkpointers store serialized state snapshots keyed by a `thread_id`.
Using a consistent `thread_id` allows resuming execution, inspecting prior checkpoints, and replaying or branching from an earlier step.
