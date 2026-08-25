"""
cycle67b_iterative_compute_noise.py -- Probe B v1+v2: where does "iteration as a compute axis" break?
Companion to cycle67 (v0 = clean, KEEP). Tests robustness under a LOSSY step (per-step noise).

FINDINGS (2026-06-15, all gradcheck PASS):
 v1 (this file's discrete sibling): with a per-step SOFTMAX re-discretization, extrapolation k<=6 -> k<=14
    is robust even at sigma=3.0 (deep-k == shallow-k == 1.000). The discretizing step is an error-correcting
    attractor -> noise can't accumulate.
 v2 (this file, CONTINUOUS state, readout only at end): remove that bottleneck and error COMPOUNDS with
    depth. sigma<=0.2 robust; at sigma=0.4 shallow-k 0.956 vs deep-k 0.866 (9-pt depth-dependent gap).
 MECHANISM: iteration extends computation past training depth for free ONLY if each step re-projects to a
    clean state manifold. The error-correction lives in the DISCRETIZATION, not the iteration.
 RION implication: looped/recurrent inference adds robust effective depth IFF there is a re-discretization
    between passes (discrete tokens / quantized memory read). Continuous-latent looping accumulates error.

Run (sandbox): python3 cycles/cycle67b_iterative_compute_noise.py
"""
import numpy as np
M,D=10,16; K_TRAIN=6; K_MAX=14
rng=np.random.default_rng(0); perm=rng.permutation(M)
E=rng.standard_normal((M,D))/np.sqrt(D)            # fixed state embeddings
def fk(s,k):
    for _ in range(k): s=perm[s]
    return s
def softmax(z): z=z-z.max(-1,keepdims=True); e=np.exp(z); return e/e.sum(-1,keepdims=True)
def init(seed=0):
    r=np.random.default_rng(seed)
    return {"W":np.eye(D)+r.standard_normal((D,D))*0.05,"b":np.zeros(D)}
def fwd(P,s0,N,noise):
    h=E[s0]; cache=[]
    for t in range(N):
        pre=h@P["W"]+P["b"]; ht=np.tanh(pre)
        if noise is not None: ht=ht+noise[t]
        cache.append((h,pre)); h=ht
    logits=h@E.T; return logits,softmax(logits),h,cache
def loss_grad(P,s0,N,tgt,noise=None):
    logits,p,h,cache=fwd(P,s0,N,noise); n=len(s0)
    loss=-np.log(p[np.arange(n),tgt]+1e-12).mean()
    g={k:np.zeros_like(v) for k,v in P.items()}
    dl=p.copy(); dl[np.arange(n),tgt]-=1; dl/=n      # dL/dlogits
    dh=dl@E                                           # into final h
    for t in range(N-1,-1,-1):
        hprev,pre=cache[t]
        dpre=dh*(1-np.tanh(pre)**2)
        g["W"]+=hprev.T@dpre; g["b"]+=dpre.sum(0)
        dh=dpre@P["W"].T
    return loss,g
P=init(1); r=np.random.default_rng(2); B=4; N=4
s0=r.integers(0,M,B); tgt=np.array([fk(si,N) for si in s0]); noise=[r.standard_normal((B,D))*0.3 for _ in range(N)]
_,g=loss_grad(P,s0,N,tgt,noise); eps=1e-5; mx=0
for k in P:
    fl=P[k].ravel()
    for _ in range(6):
        i=r.integers(0,fl.size); o=fl[i]
        fl[i]=o+eps; lp,_=loss_grad(P,s0,N,tgt,noise); fl[i]=o-eps; lm,_=loss_grad(P,s0,N,tgt,noise); fl[i]=o
        mx=max(mx,abs((lp-lm)/(2*eps)-g[k].ravel()[i])/(abs((lp-lm)/(2*eps))+1e-12))
print(f"gradcheck (continuous) max rel err={mx:.2e} -> {'PASS' if mx<1e-4 else 'FAIL'}\n",flush=True)
def train(sigma,steps=6000,B=128,lr=0.02,seed=1):
    P=init(seed); rr=np.random.default_rng(seed+3); mom={k:np.zeros_like(v) for k,v in P.items()}
    for t in range(steps):
        sset=rr.integers(0,M,B); k=rr.integers(1,K_TRAIN+1,B)
        g={kk:np.zeros_like(v) for kk,v in P.items()}
        for kv in range(1,K_TRAIN+1):
            mask=k==kv
            if not mask.any(): continue
            nz=[rr.standard_normal((mask.sum(),D))*sigma for _ in range(kv)] if sigma>0 else None
            tg=np.array([fk(si,kv) for si in sset[mask]])
            l,gi=loss_grad(P,sset[mask],kv,tg,nz)
            for kk in P: g[kk]+=gi[kk]*mask.sum()/B
        for kk in P: mom[kk]=0.9*mom[kk]+g[kk]; P[kk]-=lr*mom[kk]
    return P
def acc(P,k,sigma,n=600,seed=9):
    r=np.random.default_rng(seed); ss=r.integers(0,M,n)
    nz=[r.standard_normal((n,D))*sigma for _ in range(k)] if sigma>0 else None
    _,p,_,_=fwd(P,ss,k,nz); return float((p.argmax(1)==np.array([fk(si,k) for si in ss])).mean())
print(f"{'sigma':>6} | shallow k=1..6 | deep k=7..14 | gap (compounding?)",flush=True)
for sg in [0.0,0.05,0.1,0.2,0.4]:
    P=train(sg)
    sh=np.mean([acc(P,k,sg) for k in range(1,K_TRAIN+1)]); dp=np.mean([acc(P,k,sg) for k in range(K_TRAIN+1,K_MAX+1)])
    print(f"{sg:>6.2f} | {sh:>13.3f} | {dp:>11.3f} | {sh-dp:>5.3f}",flush=True)
print("\nper-k at sigma=0.2:",flush=True); P=train(0.2)
print("  k:   "+" ".join(f"{k:>4d}" for k in range(1,K_MAX+1)),flush=True)
print("  acc: "+" ".join(f"{acc(P,k,0.2):>4.2f}" for k in range(1,K_MAX+1)),flush=True)
