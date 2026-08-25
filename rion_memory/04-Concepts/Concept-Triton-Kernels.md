---
type: knowledge
description: An open-source programming language and compiler designed for writing highly efficient custom GPU compute kernels in Python.
domain: deep_learning, compilers
confidence: 100
---

# Concept: Triton Kernels

## Definition
Triton is a language and compiler designed for writing custom high-performance GPU kernels in Python, allowing researchers to write GPU code that matches or exceeds hand-written CUDA C without its complexity.

## Context
In Category 2 (Better Utilization) of [[Rion]]'s research roadmap, writing custom Triton integration is identified as a primary path to achieving literal speedups (e.g. for custom [[Concept-SwiGLU|SwiGLU]] activation, RMSNorm, or gated gradient scaling). It bypasses the overhead of standard PyTorch operators by fusing multiple operations into a single GPU kernel.

## How It Works
1. **Block-Level Programming**: Rather than writing thread-level CUDA code, Triton operates on blocks of data (e.g. 1D or 2D tensors of size 128, 256, etc.).
2. **Compiler Optimization**: The Triton compiler automatically handles memory coalescing, shared memory allocation, thread synchronization, and instruction scheduling.
3. **Python Integration**: Triton kernels are written in Python using `@triton.jit` and compiled JIT (Just-In-Time) when first called.

## Related Concepts
- [[Research-Strategy]]
- [[Rion-Architecture]]

## References
- Tillet et al. (2019) "Triton: An Intermediate Language and Compiler for Tiled [[Concept-Artificial-Neural-Network|Neural Networks]]"
```
