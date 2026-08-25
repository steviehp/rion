"""
block_optim.py -- Block-wise Coordinate Optimizer (BAdam-style wrapper)
Reference: Ledzy/BAdam (NeurIPS 2024)

Trains full-parameter models on a single GPU by optimizing ONE transformer block at a time.
Freezes all blocks except the active block, maintaining optimizer state (such as SOAP / AdamW)
for only that single block in VRAM. Rotates through blocks periodically.
"""

import torch
from typing import List, Optional, Type


class BlockOptimizer:
    """
    Wraps a base optimizer (e.g. SOAP or AdamW) to perform Block Coordinate Descent.

    Args:
        model: PyTorch model containing sequential transformer blocks
        block_prefix_list: List of parameter name prefixes representing blocks (e.g. ['blocks.0.', 'blocks.1.', ...])
        base_optimizer_cls: Optimizer class to use per block (e.g. SOAP)
        optimizer_kwargs: Keyword arguments passed to base_optimizer_cls
        switch_block_every: Number of optimizer steps per block before switching (default: 50)
    """

    def __init__(
        self,
        model: torch.nn.Module,
        block_prefix_list: List[str],
        base_optimizer_cls: Type[torch.optim.Optimizer],
        optimizer_kwargs: Optional[dict] = None,
        switch_block_every: int = 50,
    ):
        self.model = model
        self.block_prefix_list = block_prefix_list
        self.base_optimizer_cls = base_optimizer_cls
        self.optimizer_kwargs = optimizer_kwargs or {}
        self.switch_block_every = max(1, switch_block_every)

        self.current_block_idx = 0
        self.step_count = 0
        self.optimizer: Optional[torch.optim.Optimizer] = None

        # Freeze all parameters initially
        for p in self.model.parameters():
            p.requires_grad_(False)

        # Activate the first block
        self._activate_block(0)

    def _activate_block(self, block_idx: int):
        self.current_block_idx = block_idx % len(self.block_prefix_list)
        active_prefix = self.block_prefix_list[self.current_block_idx]

        # Freeze all parameters
        for p in self.model.parameters():
            p.requires_grad_(False)

        # Unfreeze only the active block's parameters
        active_params = []
        for name, p in self.model.named_parameters():
            if name.startswith(active_prefix):
                p.requires_grad_(True)
                active_params.append(p)

        # Free previous optimizer state from VRAM
        if self.optimizer is not None:
            del self.optimizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Instantiate fresh optimizer for the active block
        self.optimizer = self.base_optimizer_cls(active_params, **self.optimizer_kwargs)

    def step(self, closure=None):
        if self.optimizer is None:
            return None

        loss = self.optimizer.step(closure=closure)
        self.step_count += 1

        # Check if it's time to rotate to the next transformer block
        if self.step_count % self.switch_block_every == 0:
            next_block = (self.current_block_idx + 1) % len(self.block_prefix_list)
            self._activate_block(next_block)

        return loss

    def zero_grad(self, set_to_none: bool = True):
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        return {
            "current_block_idx": self.current_block_idx,
            "step_count": self.step_count,
            "opt_state": self.optimizer.state_dict() if self.optimizer is not None else None,
        }

    def load_state_dict(self, state_dict: dict):
        self.current_block_idx = state_dict.get("current_block_idx", 0)
        self.step_count = state_dict.get("step_count", 0)
        self._activate_block(self.current_block_idx)
        if state_dict.get("opt_state") and self.optimizer is not None:
            self.optimizer.load_state_dict(state_dict["opt_state"])

    @property
    def current_block_name(self) -> str:
        return self.block_prefix_list[self.current_block_idx]

