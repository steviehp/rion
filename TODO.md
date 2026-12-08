# Rion -> CachyOS Linux (ZBook + RTX PRO 2000 eGPU) Migration TODO

Everything tracked in git is live at **https://github.com/steviehp/rion**.
Everything too large for GitHub (`~32.4 GB` of checkpoints + pre-tokenized data) is staged on the **`COS_202603` USB flash drive** under `rion_transfer/` using the exact same folder layout as the repo.

---

## What's Inside `rion_transfer/` on the Flash Drive

| Path inside `rion_transfer/` | Size | Purpose |
| :--- | :--- | :--- |
| `checkpoints/rion-4b-healed/step_25000.pt` | `6.82 GB` | Resume `rion-4b` (`3.46B`, `ctx=4096`) healing pretrain right at step 25,000 |
| `checkpoints/rion-4b-healed/best.pt` | `6.44 GB` | Best validation-loss `rion-4b-healed` weights so far (+ `training_log.json` & `pretrain_status.json`) |
| `checkpoints/rion-500m-rag-mt2/best.pt` | `1.93 GB` | Default daily-driver `500M` multi-turn RAG chat model (`run_rag.py`) |
| `checkpoints/rion-500m-rag-think3/best.pt` | `1.93 GB` | Latest `<thinking>` `500M` RAG SFT checkpoint |
| `checkpoints/rion-500m/best.pt` | `1.93 GB` | Pretrained `500M` base model (for fresh SFT, GRPO, or Minitron teacher distillation) |
| `checkpoints/mouth-v2/` | `0.10 GB` | Lightweight router checkpoints |
| `data/pretrain_v2/` (`train.bin`, `val.bin`, `meta.json`) | `13.05 GB` | Pre-tokenized 7B-token `uint16` memmap pretrain corpus (0 RAM overhead) |
| `data/vault_index.pt` | `3.2 MB` | Pre-built `rion_memory/` vector index so `run_rag.py` runs immediately |
| `data/rag_sft_v2_mt16/` & `data/rag_sft_v2_mt16_think3/` | `0.18 GB` | SFT training traces for post-heal fine-tuning |

---

## Step-by-Step Setup on the CachyOS ZBook

### 1. Check That CachyOS Sees Both GPUs (Internal Laptop GPU + PRO 2000 eGPU)
Open a terminal on CachyOS and run:
```bash
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv
```
- Make sure the **RTX PRO 2000** (`16303 MiB`, compute cap `12.0`) shows up alongside the laptop GPU.
- Also check that `CUDA_VISIBLE_DEVICES` isn't hardcoded in `~/.bashrc` / `~/.zshrc` (`echo $CUDA_VISIBLE_DEVICES` should be empty).

### 2. Clone the Repo From GitHub
```bash
cd ~
git clone https://github.com/steviehp/rion.git
cd ~/rion
```

### 3. Copy the Heavy Files Off the USB Flash Drive Into `~/rion`
Plug the `COS_202603` flash drive into the ZBook. Once mounted (usually under `/run/media/$USER/COS_202603`), either run the included helper script:
```bash
bash /run/media/$USER/COS_202603/install_into_rion.sh ~/rion
```
**Or** copy manually with `rsync`:
```bash
rsync -avh --progress /run/media/$USER/COS_202603/rion_transfer/ ~/rion/
```

### 4. Create the Python Virtual Env & Install CUDA PyTorch + Speedup Packages
```bash
cd ~/rion
# On CachyOS (Arch-based), make sure python & base build headers exist:
sudo pacman -S --needed python python-pip git rsync base-devel

python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Install latest PyTorch with CUDA 12.8+ (required for Blackwell sm_120):
pip install torch --index-url https://download.pytorch.org/whl/cu128

# Install Rion dependencies + Linux Blackwell speedup packages:
pip install -r requirements.txt
pip install apollo-torch torchao model2vec
```
*(Note: `cupy` in `requirements.txt` is only needed for `run_serving.py`; if `pip install cupy` tries to build from source on Linux, skip it and install the prebuilt wheel `pip install cupy-cuda12x` instead).*

---

## Smoke Tests & Launching Training on CachyOS

### A. Quick Test: Chat With `rion-500m` (`0.18s` Local RAG)
```bash
cd ~/rion && source .venv/bin/activate
python run_rag.py
```
*(Or test the newer thinking checkpoint: `python run_rag.py --ckpt checkpoints/rion-500m-rag-think3/best.pt`).*

### B. Resume `rion-4b` (`3.46B`, `ctx=4096`) Healing at Step `25,000` on the PRO 2000 eGPU

**Option 1 — Safe Exact Resume (`BAdam` + Linux per-block `torch.compile` + chunked loss + `--ckpt-every 2`):**
```bash
python cycles/pretrain_500m.py \
    --gpu "pro 2000" \
    --model 4b \
    --data data/pretrain_v2 \
    --resume checkpoints/rion-4b-healed/step_25000.pt \
    --out checkpoints/rion-4b-healed \
    --max-steps 150000 \
    --batch-size 1 \
    --accum 4 \
    --max-lr 1e-4 \
    --min-lr 1e-5 \
    --warmup 2000 \
    --badam \
    --compile \
    --ckpt-every 2
```

**Option 2 — Train All 66 Layers Every Step (`APOLLO-Mini` instead of 1-block BAdam):**
```bash
python cycles/pretrain_500m.py \
    --gpu "pro 2000" \
    --model 4b \
    --data data/pretrain_v2 \
    --resume checkpoints/rion-4b-healed/step_25000.pt \
    --out checkpoints/rion-4b-healed \
    --max-steps 150000 \
    --batch-size 1 \
    --accum 4 \
    --max-lr 1e-4 \
    --min-lr 1e-5 \
    --warmup 2000 \
    --optimizer apollo \
    --compile
```
*(Add `--fp8` to either command to test `torchao` Blackwell `Float8Linear` Tensor Core matmuls).*

### C. How to Run Detached (Survives Closing Terminal) & Pause Cleanly
- **Run in `tmux` so you can close the terminal:**
  ```bash
  sudo pacman -S --needed tmux
  tmux new -s rion
  # run your pretrain command inside tmux
  # press Ctrl+B then D to detach; run `tmux attach -t rion` anytime to check logs
  ```
- **Pause cleanly at any step (saves `pause.pt` and exits safely before unplugging the eGPU):**
  ```bash
  touch ~/rion/checkpoints/rion-4b-healed/PAUSE
  ```

---

## Next Speed & IQ Upgrades Queued Up (`docs/plans/futureplans.md` Sections 9 & 10)
- [ ] **A/B Benchmark on CachyOS (Section 9A):** Run 200 steps each of `BAdam + compile`, `APOLLO-Mini + compile`, and `+ --fp8` to pick the fastest `tok/s` and loss-drop/hour winner.
- [ ] **Afternoon Quick Wins (Zero Retraining):**
  - [ ] Swap `top_k=50` in `src/rion_transformer.py` for **`Min-p` (`0.05`) + `DRY` repetition penalty** (Gem #21).
  - [ ] Add 30-line **Prompt Lookup Decoding** for `2×–4×` faster RAG replies with zero draft model (Gem #12).
  - [ ] Add 20-line **HippoRAG Personalized PageRank** walk over `rion_memory/`'s 1,402 `[[wikilinks]]` inside `VaultRetriever` (Gem #9).
  - [ ] Swap `all-MiniLM-L6-v2` GPU encoder for **`model2vec`** static CPU embeddings (`500×` faster, `0 MB` GPU VRAM — Gem #11).
- [ ] **Big-Swing Training Multipliers:**
  - [ ] Test **Minitron top-k logit distillation** (`40×` fewer tokens to heal `rion-4b` than raw text — Gem #1).
  - [ ] Drop 3-line **Cautious Optimizer mask (`u * g > 0`)** into `Muon` / `AdamW` (Gem #3).
  - [ ] Try **`Search-R1` single-GPU GRPO** (~1–2 hours on `rion-500m`) or **Karpathy's `autoresearch`** overnight loop (Gems #13–#14).
