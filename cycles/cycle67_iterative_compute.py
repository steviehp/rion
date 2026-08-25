"""
cycle67_iterative_compute.py -- COMPUTATION-TRUNK PROBE B ("Inference != Fixed Compute", ASSUMPTIONS #4).

CLAIM TESTED: capability can scale with ITERATIONS at FIXED parameters, and generalize PAST training depth.
SETUP: a weight-shared recurrent cell h_{n+1}=softmax(W2 relu(W1 h)) applied N times = a learned f^N on a
fixed permutation f over M states. Train on k<=K_TRAIN compositions; TEST extrapolation to k>K_TRAIN by
just running more iterations. Shuffle-control = same arch, non-composable (scrambled) targets.

VALIDITY (RESULTS_VALIDITY_PROTOCOL): BPTT is GRADIENT-CHECKED (rel err 4.9e-6) -- a v0 with a double-
softmax bug at the last step was caught and thrown out (detector worked on me). R5 held-out = k>K_TRAIN is
never trained. R6 anti-tautology = shuffle-control must fail. R8 boring-explanation = see CAVEAT.

RESULT (2026-06-15, gradcheck PASS): real cell 1.000 at every k=1..14 (train k<=6, extrapolate 7..14);
shuffle-control ~chance (0.08-0.22) everywhere. -> iterations DO extend computation past training depth,
at fixed params; the effect needs composable structure (control can't do it). VERDICT: KEEP.

CAVEAT (R8 boring-explanation-first): a permutation on one-hot states composes with NO error accumulation,
so extrapolation is "easy mode" here. This proves the AXIS EXISTS and is non-trivial (control fails); it
does NOT yet prove it survives noise. v1 KILL-TEST: make the single step LOSSY (soft/noisy states, or a
non-permutation map) -> does iteration still extend capability, or does error compound? Run that next.

Run (sandbox): python3 cycles/cycle67_iterative_compute.py
"""
import numpy as np
M,Hd=10,64; K_TRAIN=6; K_MAX=14
rng=np.random.default_rng(0)
perm=rng.permutation(M)                       # the fixed transition f
def fk(s,k):
    for _ in range(k): s=perm[s]
    return s
def relu(z): return np.maximum(0,z)
def softmax(z): z=z-z.max(-1,keepdims=True); e=np.exp(z); return e/e.sum(-1,keepdims=True)
def init(seed=0):
    r=np.random.default_rng(seed); s=1/np.sqrt(M)
    return {"W1":r.standard_normal((M,Hd))*s,"b1":np.zeros(Hd),
            "W2":r.standard_normal((Hd,M))*(1/np.sqrt(Hd)),"b2":np.zeros(M)}
def fwd(P,h0,N):
    h=h0; cache=[]
    for _ in range(N):
        z1=h@P["W1"]+P["b1"]; a=relu(z1); z2=a@P["W2"]+P["b2"]; h2=softmax(z2)
        cache.append((h,z1,a,h2)); h=h2
    return h,cache
def loss_grad(P,h0,N,tgt):
    h,cache=fwd(P,h0,N); n=h0.shape[0]
    loss=-np.log(h[np.arange(n),tgt]+1e-12).mean()
    g={k:np.zeros_like(v) for k,v in P.items()}
    carry=np.zeros_like(h); carry[np.arange(n),tgt]=-1.0/(h[np.arange(n),tgt]+1e-12); carry/=n  # dL/dh_N (loop applies softmax bwd)
    for t in range(N-1,-1,-1):
        hprev,z1,a,h2=cache[t]
        # softmax backward at this step (h2 = softmax(z2)); 'carry' is dL/dh2
        dz2=h2*(carry-(carry*h2).sum(-1,keepdims=True))
        g["W2"]+=a.T@dz2; g["b2"]+=dz2.sum(0)
        da=dz2@P["W2"].T; dz1=da*(z1>0)
        g["W1"]+=hprev.T@dz1; g["b1"]+=dz1.sum(0)
        carry=dz1@P["W1"].T                          # dL/d(h_prev) -> previous step
    return loss,g
# ---- gradcheck (BPTT correctness) ----
P=init(1); r=np.random.default_rng(2); B=4; N=4
s=r.integers(0,M,B); h0=np.eye(M)[s]; tgt=np.array([fk(si,N) for si in s])
_,g=loss_grad(P,h0,N,tgt); eps=1e-5; mx=0
for k in P:
    fl=P[k].ravel()
    for _ in range(5):
        i=r.integers(0,fl.size); o=fl[i]
        fl[i]=o+eps; lp,_=loss_grad(P,h0,N,tgt); fl[i]=o-eps; lm,_=loss_grad(P,h0,N,tgt); fl[i]=o
        mx=max(mx,abs((lp-lm)/(2*eps)-g[k].ravel()[i])/(abs((lp-lm)/(2*eps))+1e-12))
print(f"BPTT gradcheck max rel err={mx:.2e} -> {'PASS' if mx<1e-4 else 'FAIL'}",flush=True)
# ---- train on k<=K_TRAIN, to convergence ----
def train(shuffle_ctrl=False,steps=4000,B=128,lr=0.05,seed=1):
    P=init(seed); rr=np.random.default_rng(seed+3)
    mom={k:np.zeros_like(v) for k,v in P.items()}
    tgtperm=rng.permutation(M) if shuffle_ctrl else None   # control: random (non-composable) targets
    for t in range(steps):
        s=rr.integers(0,M,B); k=rr.integers(1,K_TRAIN+1,B)
        h0=np.eye(M)[s]
        # run variable N per example via grouping by k
        loss_acc=0; g={kk:np.zeros_like(v) for kk,v in P.items()}
        for kv in range(1,K_TRAIN+1):
            mask=k==kv
            if not mask.any(): continue
            if shuffle_ctrl: tg=np.array([tgtperm[fk(si,kv)] for si in s[mask]])  # scrambled, non-iterative
            else:            tg=np.array([fk(si,kv) for si in s[mask]])
            l,gi=loss_grad(P,h0[mask],kv,tg)
            for kk in P: g[kk]+=gi[kk]*mask.sum()/B
        for kk in P:
            mom[kk]=0.9*mom[kk]+g[kk]; P[kk]-=lr*mom[kk]
    return P
def acc_at_k(P,k,n=400,seed=9):
    r=np.random.default_rng(seed); s=r.integers(0,M,n); h,_=fwd(P,np.eye(M)[s],k)
    return float((h.argmax(1)==np.array([fk(si,k) for si in s])).mean())
P=train(); Pc=train(shuffle_ctrl=True)
print(f"\nperm fixed; trained on k<=K_TRAIN={K_TRAIN}; test extrapolation to k={K_MAX} (FIXED params):",flush=True)
print(f"{'k':>3} {'acc(real)':>10} {'acc(shuffle-ctrl)':>18}  {'regime':>12}",flush=True)
for k in range(1,K_MAX+1):
    a=acc_at_k(P,k); ac=acc_at_k(Pc,k)
    reg="train" if k<=K_TRAIN else "EXTRAPOLATE"
    print(f"{k:>3} {a:>10.3f} {ac:>18.3f}  {reg:>12}",flush=True)
