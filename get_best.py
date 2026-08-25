import torch
ckpt=torch.load('checkpoints/rion-125m/best.pt', map_location='cpu', weights_only=False)
print(f"Best Step: {ckpt['step']}")
print(f"Best Val Loss: {ckpt['val_loss']:.4f}")
