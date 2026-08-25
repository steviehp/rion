---
type: model
developer: OpenAI
year: 2024
architecture: Diffusion Transformer (DiT)
---

# Sora

## Overview
Sora is [[OpenAI]]'s text-to-video generation model. It can generate videos up to one minute long while maintaining high visual quality and adherence to the user's prompt.

## Technical Specifications
- **Architecture**: Diffusion Transformer (DiT) operating on spacetime patches.
- **Spacetime Patches**: Compresses video frames into 3D patches, analogous to text tokens.
- **Capability**: Handles complex scenes with multiple characters, specific motion types, and detailed background physics.

## Notes
Sora demonstrated that scaling diffusion transformers leads to emergent physical simulation capabilities (e.g., maintaining 3D consistency and object permanence), serving as a "world simulator."
