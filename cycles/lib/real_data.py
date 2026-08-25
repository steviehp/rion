"""real_data.py -- tractable real-text testbed over RION's v2 corpus (data/pretrain_v2/*.bin).
Maps the 32k vocab down to top-K most-frequent tokens (+UNK) so nano_rion runs in NumPy, while
preserving REAL sequential redundancy / long-tail. Sequences sampled from the actual memmap."""
import numpy as np
from pathlib import Path

DDIR = Path(__file__).parent.parent.parent / "data" / "pretrain_v2"

def build_remap(K=1024, sample=2_000_000, seed=0):
    a = np.memmap(DDIR/"train.bin", dtype=np.uint16, mode="r")
    s = np.asarray(a[:sample])
    vals, cnts = np.unique(s, return_counts=True)
    top = vals[np.argsort(cnts)[::-1][:K-1]]          # K-1 real tokens, id 0 reserved for UNK
    remap = np.zeros(32000, dtype=np.int64)           # default -> UNK(0)
    for newid, oldid in enumerate(top, start=1):
        remap[oldid] = newid
    cover = cnts[np.argsort(cnts)[::-1][:K-1]].sum()/len(s)
    return remap, K, float(cover)

class RealData:
    def __init__(self, K=1024, T=24, seed=0):
        self.remap, self.V, self.cover = build_remap(K, seed=seed)
        self.T = T
        self.train = np.memmap(DDIR/"train.bin", dtype=np.uint16, mode="r")
        self.val   = np.memmap(DDIR/"val.bin",   dtype=np.uint16, mode="r")
    def batch(self, split, B, rng):
        arr = self.train if split=="train" else self.val
        T = self.T; n = len(arr)
        ix = rng.integers(0, n - T - 1, B)
        x = np.stack([self.remap[np.asarray(arr[i:i+T])] for i in ix])
        y = np.stack([self.remap[np.asarray(arr[i+1:i+1+T])] for i in ix])
        return x, y

if __name__ == "__main__":
    rd = RealData(K=1024)
    print(f"V={rd.V}, top-{rd.V-1} cover {100*rd.cover:.1f}% of tokens, T={rd.T}")
    x,y = rd.batch("train", 4, np.random.default_rng(0))
    print("batch shape", x.shape, "sample remapped ids", x[0,:8].tolist())
