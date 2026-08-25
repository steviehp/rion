"""
cycle68c_deep_ripple_smoke.py -- DEEP RIPPLE SMOKE TEST. Target explanation to kill: "Cr isn't recomputing
a chain, it just memorized a composed lookup." Attack: 3 independent facts (a,b,c) feed a depth-4 chain;
train on 700/1000 (a,b,c) triples, eval on HELD-OUT triples; watch held-out accuracy vs chain depth.

DETECTOR CATCH (v1, retracted): first rules were modular-LINEAR -> the chain collapses to an additively
SEPARABLE function of a,b,c -> held-out generalizes for FREE from marginals (every a/b/c value is seen),
giving held-out 1.000 at all depths = Outcome C ("suspicious, did I make it memorizable again?"). YES.
Separability dodged the test. Fixed with NON-SEPARABLE multiplicative interactions (this file).

RESULT (v2, non-separable, gradcheck PASS 3.4e-9; single seed):
  depth1 tax(a)        seen 1.000  held-out 0.993
  depth2 budget(a,b)   seen 1.000  held-out 0.897
  depth3 profit(a,b,c) seen 1.000  held-out 0.727
  depth4 rating(a,b,c) seen 1.000  held-out 0.653   (chance 0.10)
WHICH EXPLANATION DIED: both pure ones. "Genuine deep recompute" dies (held-out<1, decays with depth).
"Pure lookup" dies (held-out >> chance = real compositional generalization). TRUTH: one-shot recompute is
REAL but SHALLOW -- computes a hop or two, then erodes toward memorization (seen stays 1.000) as depth grows.
CONFOUND (honest): depth and #interacting-facts rise together here (tax needs a; rating needs a,b,c), so
"degrades with depth" and "degrades with joint-input breadth" are not separated. Single seed.
MERGE HYPOTHESIS (now data-motivated, not aesthetic): the feedforward depth ceiling is exactly what cycle67
patched -- an ITERATIVE recompute (compute->re-discretize->compute) should lift deep held-out where the
one-shot map fails. That iterative-recompute test is the cycle67+68 branch-merge experiment.

Run (sandbox): python3 cycles/cycle68c_deep_ripple_smoke.py
"""
import numpy as np
NV,QT,NCLS,H=10,4,10,64
rng=np.random.default_rng(0)
def r1(a): return (3*a+1)%NCLS
def r2(tax,b): return (tax*(b+1)+b)%NCLS          # tax x b interaction (non-separable)
def r3(c,bud): return ((c+1)*(bud+1))%NCLS        # c x budget interaction
def r4(pf,a,c): return ((pf+1)*(a+1)+c)%NCLS      # profit x a interaction, re-inject c
def chain(a,b,c):
    tax=r1(a); bud=r2(tax,b); pf=r3(c,bud); rt=r4(pf,a,c); return [tax,bud,pf,rt]
def relu(z): return np.maximum(0,z)
def softmax(z): z=z-z.max(-1,keepdims=True); e=np.exp(z); return e/e.sum(-1,keepdims=True)
def init(din,seed):
    r=np.random.default_rng(seed)
    return {"W1":r.standard_normal((din,H))*np.sqrt(2/din),"b1":np.zeros(H),
            "W2":r.standard_normal((H,NCLS))*np.sqrt(1/H),"b2":np.zeros(NCLS)}
def fwd(P,X):
    z1=X@P["W1"]+P["b1"]; a=relu(z1); return softmax(a@P["W2"]+P["b2"]),(X,z1,a)
def grad(P,X,y):
    p,(X,z1,a)=fwd(P,X); n=len(y); loss=-np.log(p[np.arange(n),y]+1e-12).mean()
    dz2=p.copy(); dz2[np.arange(n),y]-=1; dz2/=n; da=dz2@P["W2"].T; dz1=da*(z1>0)
    return loss,{"W2":a.T@dz2,"b2":dz2.sum(0),"W1":X.T@dz1,"b1":dz1.sum(0)}
DIN=3*NV+QT
def X_of(a,b,c,q):
    n=len(a); X=np.zeros((n,DIN)); X[np.arange(n),a]=1; X[np.arange(n),NV+b]=1
    X[np.arange(n),2*NV+c]=1; X[np.arange(n),3*NV+q]=1; return X
trip=np.array([(a,b,c) for a in range(NV) for b in range(NV) for c in range(NV)])
perm=rng.permutation(len(trip)); seen=trip[perm[:700]]; held=trip[perm[700:]]
P=init(DIN,1); rr=np.random.default_rng(2); mom={k:np.zeros_like(v) for k,v in P.items()}
for t in range(20000):
    idx=rr.integers(0,700,256); q=rr.integers(0,QT,256)
    a,b,c=seen[idx,0],seen[idx,1],seen[idx,2]; y=np.array([chain(a[i],b[i],c[i])[q[i]] for i in range(256)])
    _,g=grad(P,X_of(a,b,c,q),y)
    for k in P: mom[k]=0.9*mom[k]+g[k]; P[k]-=0.05*mom[k]
def acc(tr,q):
    a,b,c=tr[:,0],tr[:,1],tr[:,2]; pred=fwd(P,X_of(a,b,c,np.full(len(tr),q)))[0].argmax(1)
    tgt=np.array([chain(a[i],b[i],c[i])[q] for i in range(len(tr))]); return float((pred==tgt).mean())
print("NON-SEPARABLE rules. depth | quantity | SEEN | HELD-OUT (real test)")
for q,name in [(0,"tax   (a)"),(1,"budget(a,b)"),(2,"profit(a,b,c)"),(3,"rating(a,b,c)")]:
    print(f"  {q+1}   | {name:14} | {acc(seen,q):.3f} |  {acc(held,q):.3f}",flush=True)
print(f"\nchance={1/NCLS:.2f}. Held-out drop (esp. deep) => memorizer. Held-out stays high => genuine compute.",flush=True)
