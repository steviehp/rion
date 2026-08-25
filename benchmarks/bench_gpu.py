import os
import sys
import time

# Ensure we use the Blackwell GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-262c6aed-5924-6adf-c50a-e626aefc4848"

import torch
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rion_transformer import RionTransformer, RionConfig

print("Device:", torch.cuda.get_device_name(0))

cfg = RionConfig.rion_125m(vocab_size=32000)
model = RionTransformer(cfg).to("cuda:0")
print(f"Model params: {model.count_parameters():,}")

x = torch.randint(0, 32000, (8, 1024), device="cuda:0")
y = torch.randint(0, 32000, (8, 1024), device="cuda:0")

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
scaler = torch.amp.GradScaler("cuda")

print("Warming up...")
for _ in range(5):
    optimizer.zero_grad()
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        _, loss = model(x, y)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

torch.cuda.synchronize()
print("Benchmarking...")
t0 = time.time()
steps = 10
for i in range(steps):
    optimizer.zero_grad()
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        _, loss = model(x, y)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
torch.cuda.synchronize()
t1 = time.time()

print(f"Time per step (batch_size=8, grad_accum=1): {(t1 - t0) / steps:.4f}s")
