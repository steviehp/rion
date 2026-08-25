# Gated Parametric Learning

If the core tries to memorize what's already in the database, it wastes capacity.
[[Rion]] uses an online [[Concept-Memory-Gated-Training|memory-gated training]] rule to actively scale down gradient updates on matching tokens.
This gating coefficient lambda is computed as 0.85 * exp(-d_min^2 / 0.6) * normalized_entropy.

