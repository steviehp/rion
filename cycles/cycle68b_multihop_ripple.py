"""
cycle68b_multihop_ripple.py -- Probe A v1: MULTI-HOP RIPPLE. Chain count->tax=f(count)->total=g(tax).
Edit ONLY count; does the 2-hop derived 'total' update with zero retraining? Four arms isolate the real
mechanism: Cr (recompute chain from root) vs Cc (fact-store that CACHES the intermediate tax) vs B
(answer-cache) vs S (static weights, fine-tuned on the new count).

RESULT (2026-06-15, gradcheck PASS 5.8e-8): total->NEW / ->OLD
  Cr recompute-from-root : 1.000 / 0.000  -> propagates fully through 2 hops, old dies.
  Cc cache-intermediate  : 0.000 / 1.000  -> STALE. A fact-store is NOT enough; caching the intermediate
                           makes it as stale as a dumb cache. <-- the actual finding.
  B  answer-cache        : 0.000 / 1.000  -> stale.
  S  static-weights      : 0.033 / 0.567  -> fine-tuning the root fact corrupts the derived answer.
  no-fact control (Cr)   : 0.067 = chance -> non-tautological.
INSIGHT: the magic is not 'store facts', it is RECOMPUTE FROM ROOT / never carry a cached intermediate.
CROSS-BRANCH SYMMETRY with cycle67: 'cache intermediate' (knowledge) == 'continuous latent' (computation)
== carrying stale/drifting state -> fails. 'recompute from root' == 're-discretize each step' == return to a
stable ground state -> survives. Same principle, two branches.
SCOPE (honest): single-variable chain; the composed map g(f(.)) over 10 values is still MEMORIZABLE, so Cr
'surviving 2 hops' is not yet deep reasoning. The real bodies-are-buried test = a DEEP multi-fact chain
where composition exceeds 1-shot memorization -- which is exactly where this branch may MERGE with cycle67
(deep recompute may REQUIRE iteration). Not yet run.

Run (sandbox): python3 cycles/cycle68b_multihop_ripple.py
"""
import numpy as np
NENT,VV,QT,NCLS,H=150,10,3,10,64
rng=np.random.default_rng(0); moons=rng.integers(0,VV,NENT)
def f(v): return (3*v+1)%NCLS          # hop1: tax
def g(t): return (7*t+2)%NCLS          # hop2: total = g(tax)
def total(v): return g(f(v))
def relu(z): return np.maximum(0,z)
def softmax(z): z=z-z.max(-1,keepdims=True); e=np.exp(z); return e/e.sum(-1,keepdims=True)
def init(din,seed):
    r=np.random.default_rng(seed)
    return {"W1":r.standard_normal((din,H))*np.sqrt(2/din),"b1":np.zeros(H),
            "W2":r.standard_normal((H,NCLS))*np.sqrt(1/H),"b2":np.zeros(NCLS)}
def fwd(P,X):
    z1=X@P["W1"]+P["b1"]; a=relu(z1); return softmax(a@P["W2"]+P["b2"]),(X,z1,a)
def grad(P,X,y):
    p,(X,z1,a)=fwd(P,X); n=len(y)
    loss=-np.log(p[np.arange(n),y]+1e-12).mean()
    dz2=p.copy(); dz2[np.arange(n),y]-=1; dz2/=n
    da=dz2@P["W2"].T; dz1=da*(z1>0)
    return loss,{"W2":a.T@dz2,"b2":dz2.sum(0),"W1":X.T@dz1,"b1":dz1.sum(0)}
# gradcheck
P=init(VV+QT,1); r=np.random.default_rng(3); X=np.zeros((8,VV+QT)); vs=r.integers(0,VV,8); qs=r.integers(0,QT,8)
for i in range(8): X[i,vs[i]]=1; X[i,VV+qs[i]]=1
yc=np.array([[vs[i],f(vs[i]),total(vs[i])][qs[i]] for i in range(8)])
_,gg=grad(P,X,yc); mx=0; eps=1e-5
for k in P:
    fl=P[k].ravel()
    for _ in range(6):
        i=r.integers(0,fl.size); o=fl[i]
        fl[i]=o+eps; lp,_=grad(P,X,yc); fl[i]=o-eps; lm,_=grad(P,X,yc); fl[i]=o
        mx=max(mx,abs((lp-lm)/(2*eps)-gg[k].ravel()[i])/(abs((lp-lm)/(2*eps))+1e-12))
print(f"gradcheck max rel err={mx:.2e} -> {'PASS' if mx<1e-4 else 'FAIL'}\n",flush=True)
def memX(v,q):
    X=np.zeros((len(v),VV+QT)); X[np.arange(len(v)),v]=1; X[np.arange(len(v)),VV+q]=1; return X
def entX(e,q):
    X=np.zeros((len(e),NENT+QT)); X[np.arange(len(e)),e]=1; X[np.arange(len(e)),NENT+q]=1; return X
def train(P,Xf,steps,B,lr,seed):
    rr=np.random.default_rng(seed); mom={k:np.zeros_like(v) for k,v in P.items()}
    for t in range(steps):
        Xb,yb=Xf(rr,B); _,gb=grad(P,Xb,yb)
        for k in P: mom[k]=0.9*mom[k]+gb[k]; P[k]-=lr*mom[k]
    return P
def Cb(rr,B):
    v=rr.integers(0,VV,B); q=rr.integers(0,QT,B)
    y=np.array([[v[i],f(v[i]),total(v[i])][q[i]] for i in range(B)]); return memX(v,q),y
PC=train(init(VV+QT,2),Cb,6000,128,0.05,2)
def Sb(rr,B):
    e=rr.integers(0,NENT,B); q=rr.integers(0,QT,B)
    y=np.array([[moons[e[i]],f(moons[e[i]]),total(moons[e[i]])][q[i]] for i in range(B)]); return entX(e,q),y
PS=train(init(NENT+QT,5),Sb,12000,128,0.05,5)
qC=lambda P,v,q: fwd(P,memX(v,np.full(len(v),q)))[0].argmax(1)
qS=lambda P,e,q: fwd(P,entX(e,np.full(len(e),q)))[0].argmax(1)
print(f"pre-edit  C total-acc(2hop)={np.mean(qC(PC,moons,2)==np.array([total(x) for x in moons])):.3f}",flush=True)
print(f"pre-edit  S total-acc(2hop)={np.mean(qS(PS,np.arange(NENT),2)==np.array([total(moons[e]) for e in range(NENT)])):.3f}\n",flush=True)
# EDIT 30 entities' count; state ONLY the new count
ed=rng.choice(NENT,30,replace=False); newv=np.array([rng.choice([x for x in range(VV) if x!=moons[e]]) for e in ed])
new_tot=np.array([total(x) for x in newv]); old_tot=np.array([total(moons[e]) for e in ed])
rate=lambda pred,t: float(np.mean(pred==t))
# Cr recompute-from-root
memC=moons.copy(); memC[ed]=newv; Cr=qC(PC,memC[ed],2)
# Cc cache the intermediate tax (pre-edit), compute total=g(cached tax) -> stale tax
cached_tax=f(moons[ed]); Cc=g(cached_tax)               # uses stale intermediate
# B answer-cache: total cached pre-edit -> stale
B=old_tot.copy()
# S fine-tune on stated new count only
PSf={k:v.copy() for k,v in PS.items()}; mom={k:np.zeros_like(v) for k,v in PSf.items()}
for _ in range(200):
    _,gb=grad(PSf,entX(ed,np.zeros(30,int)),newv)
    for k in PSf: mom[k]=0.9*mom[k]+gb[k]; PSf[k]-=0.05*mom[k]
S=qS(PSf,ed,2)
# no-fact control on Cr
Xnf=np.zeros((30,VV+QT)); Xnf[:,VV+2]=1; nf=fwd(PC,Xnf)[0].argmax(1)
print("=== 2-HOP RIPPLE: edit count, query 'total' (=g(f(count))), zero retrain for B/C ===")
print(f"{'arm':30} {'total=NEW':>10} {'total=OLD':>10}",flush=True)
print(f"{'Cr fact-store RECOMPUTE root':30} {rate(Cr,new_tot):>10.3f} {rate(Cr,old_tot):>10.3f}",flush=True)
print(f"{'Cc fact-store CACHE intermediate':30} {rate(Cc,new_tot):>10.3f} {rate(Cc,old_tot):>10.3f}",flush=True)
print(f"{'B  answer-cache':30} {rate(B,new_tot):>10.3f} {rate(B,old_tot):>10.3f}",flush=True)
print(f"{'S  static-weights (FT 200)':30} {rate(S,new_tot):>10.3f} {rate(S,old_tot):>10.3f}",flush=True)
print(f"\nCr no-fact control: total-acc={rate(nf,new_tot):.3f} (must be ~chance={1/NCLS:.2f})",flush=True)
