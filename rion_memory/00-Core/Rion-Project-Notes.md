# [[Rion]] Project Notes

[[Rion]] is an integrated, resource-constrained language model architecture designed to run capable reasoning systems on low-spec local devices ("shitboxes").
Instead of building massive monolithic models, [[Rion]] decouples factual memorization, logic reasoning, and sequential context tracking.
The primary training configuration for Phase 1 is [[Rion]]-125M which uses 12 layers, 12 attention heads, and a d_model size of 768.

## Strategic Documents
- [[Research-Strategy]]: Overview of the three optimization categories and the long-term vision.
- [[Project-Assumptions]]: The Explore-mode assumptions and probes under attack.
- [[Research-Cookbook]]: The operational kitchen rules for running 1-day probes.
- [[Rion-Architecture]]: Detailed parametric core and decoupled memory architecture.

