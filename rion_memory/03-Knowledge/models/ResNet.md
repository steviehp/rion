---
type: paper
author: Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (Microsoft Research)
year: 2015
citations: 180000+
---

# Deep Residual Learning for Image Recognition

## Overview
The "ResNet paper" solved the vanishing/exploding gradient problem in extremely deep [[Concept-Artificial-Neural-Network|neural networks]] by introducing residual connections (skip connections), allowing networks to train at depths of over 100 layers.

## Key Contributions
- **Residual Learning**: Formulates layers as learning residual functions with reference to the layer inputs ($H(x) = F(x) + x$) rather than learning unreferenced functions ($H(x)$).
- **Identity Shortcut Connections**: Skip connections that perform identity mapping, adding no extra parameters or computational complexity.
- **ResNet-152**: Won 1st place in ILSVRC 2015 with 3.57% error.

## Impact
Residual connections are the single most important architectural component enabling deep networks. Every modern [[Concept-Transformer|Transformer]] uses residual connections around attention and feed-forward blocks to enable stable deep gradient flow.
