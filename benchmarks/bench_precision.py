import os
import sys
import time

# Ensure src can be resolved from the parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Benchmark function
def run_bench(device_str, precision):
    import torch
    from src.rion_transformer import RionTransformer, RionConfig
    
    cfg = RionConfig.rion_125m(vocab_size=32000)
    model = RionTransformer(cfg).to(device_str)
    
    x = torch.randint(0, 32000, (8, 1024), device=device_str)
    y = torch.randint(0, 32000, (8, 1024), device=device_str)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    scaler = torch.amp.GradScaler("cuda") if precision == "fp16" else None
    
    # Warmup
    for _ in range(3):
        optimizer.zero_grad()
        if precision == "bf16":
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            loss.backward()
            optimizer.step()
        elif precision == "fp16":
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                _, loss = model(x, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else: # fp32
            _, loss = model(x, y)
            loss.backward()
            optimizer.step()
            
    torch.cuda.synchronize()
    t0 = time.time()
    steps = 5
    for _ in range(steps):
        optimizer.zero_grad()
        if precision == "bf16":
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            loss.backward()
            optimizer.step()
        elif precision == "fp16":
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                _, loss = model(x, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else: # fp32
            _, loss = model(x, y)
            loss.backward()
            optimizer.step()
    torch.cuda.synchronize()
    t1 = time.time()
    return (t1 - t0) / steps

if __name__ == "__main__":
    dev_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    prec = sys.argv[2] if len(sys.argv) > 2 else "bf16"
    
    # Set CUDA visible device
    if dev_idx == 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-7e8c17e8-e40b-f6ca-ac51-12d5f32b9a3a"
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-262c6aed-5924-6adf-c50a-e626aefc4848"
        
    import torch
    print(f"Testing Device {dev_idx} ({torch.cuda.get_device_name(0)}) with precision {prec}...")
    t = run_bench("cuda:0", prec)
    print(f"Result: {t:.4f}s per step")
