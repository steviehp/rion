---
type: model
developer: Stability AI, Runway, LMU Munich
year: 2022
architecture: Latent Diffusion Model (LDM)
---

# Stable Diffusion

## Overview
Stable Diffusion is an open-weights latent diffusion model capable of generating photo-realistic images from text prompts. It operates in a compressed latent space rather than pixel space, lowering compute requirements.

## Technical Specifications
- **Text Encoder**: CLIP ViT-L/14
- **U-Net**: Cross-attention blocks for text conditioning.
- **Autoencoder**: Variational Autoencoder (VAE) compressing $512	imes 512$ pixels to $64	imes 64$ latent variables.

## Notes
By operating in a low-dimensional latent space, Stable Diffusion allowed high-quality image generation to run on consumer GPUs with under 10GB VRAM, sparking the open-weights generative art revolution.
