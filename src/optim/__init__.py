"""Vendored optimizers.

soap.py        -- SOAP (https://github.com/nikhilvyas/SOAP, MIT license, arXiv:2409.11321)
block_optim.py -- BAdam BlockOptimizer (https://github.com/Ledzy/BAdam, Apache-2.0,
                  NeurIPS 2024, arXiv:2404.02827), transformers import made optional.
"""
from .soap import SOAP
from .block_optim import BlockOptimizer
from .cautious import CautiousAdamW, cautious_
