"""
cycle68_online_editing.py -- Probe A: ONLINE EDITING benchmark (attacks 'Train = Freeze').
Three arms (S static-weights / B answer-cache / C fact-store+rule). Test: state ONE fact (a count), the
derived quantity (tax=rule(count)) is told to NOBODY -- does it update with ZERO retraining? Metric is the
DERIVED quantity, not recall. Anti-tautology baked in: rule head input is ONLY (retrieved value, qtype),
never entity id -> cannot memorize per-entity answers; tax is never stored in C.

RESULT (2026-06-15, gradcheck PASS 7.2e-9):
  C fact-store+rule : tax->NEW 1.000, OLD 0.000  -> propagates, old answer dies.
  B answer-cache    : tax->NEW 0.000, OLD 1.000  -> stale (stored the conclusion).
  S static-weights  : tax->NEW 0.000, OLD 0.633  -> fine-tuning on the new count did NOT update the
                      derived tax (the known ripple-edit failure of weight-memorized knowledge).
  no-fact control (C): 0.100 = chance -> non-tautological (answer came from the injected premise).
HONEST CORRECTIONS (detector on me): (1) predicted S collateral damage -> got 0.000, claim DROPPED;
  (2) C propagating is partly by-construction -- the content is the CONTRAST with B/S (how real LMs store
  derived facts). SCOPE: 1-hop derived quantity, 1 fixed rule, single seed (headline saturated; S soft).
  NEXT (v1): multi-hop ripple -- edit count, does total_bill = tax + fee update 2 hops down? + a real
  weight-editing baseline (ROME/MEMIT-style) instead of naive fine-tune.

Run (sandbox): python3 cycles/cycle68_online_editing.py
"""
import numpy as np
NENT,VV,QT,NCLS,H=150,10,2,10,64
rng=np.random.default_rng(0)
moons=rng.integers(0,VV,NENT)                 # ground-truth count per entity
def rule(v): return (3*v+1)%NCLS              # the FIXED learned rule: tax = rule(count)
def relu(z): return np.maximum(0,z)
def softmax(z): z=z-z.max(-1,keepdims=True); e=np.exp(z); return e/e.sum(-1,keepdims=True)
def init(din,seed):
    r=np.random.default_rng(seed)
    return {"W1":r.standard_normal((din,H))*np.sqrt(2/din),"b1":np.zeros(H),
            "W2":r.standard_normal((H,NCLS))*np.sqrt(1/H),"b2":np.zeros(NCLS)}
def fwd(P,X):
    z1=X@P["W1"]+P["b1"]; a=relu(z1); z2=a@P["W2"]+P["b2"]; return softmax(z2),(X,z1,a)
def grad(P,X,y):
    p,(X,z1,a)=fwd(P,X); n=len(y)
    loss=-np.log(p[np.arange(n),y]+1e-12).mean()
    dz2=p.copy(); dz2[np.arange(n),y]-=1; dz2/=n
    g={}; g["W2"]=a.T@dz2; g["b2"]=dz2.sum(0)
    da=dz2@P["W2"].T; dz1=da*(z1>0); g["W1"]=X.T@dz1; g["b1"]=dz1.sum(0)
    return loss,g
# gradcheck
P=init(VV+QT,1); r=np.random.default_rng(3); Xc=np.zeros((8,VV+QT))
vs=r.integers(0,VV,8); qs=r.integers(0,QT,8)
for i in range(8): Xc[i,vs[i]]=1; Xc[i,VV+qs[i]]=1
yc=np.array([vs[i] if qs[i]==0 else rule(vs[i]) for i in range(8)])
_,g=grad(P,Xc,yc); mx=0; eps=1e-5
for k in P:
    fl=P[k].ravel()
    for _ in range(6):
        i=r.integers(0,fl.size); o=fl[i]
        fl[i]=o+eps; lp,_=grad(P,Xc,yc); fl[i]=o-eps; lm,_=grad(P,Xc,yc); fl[i]=o
        mx=max(mx,abs((lp-lm)/(2*eps)-g[k].ravel()[i])/(abs((lp-lm)/(2*eps))+1e-12))
print(f"gradcheck max rel err={mx:.2e} -> {'PASS' if mx<1e-4 else 'FAIL'}\n",flush=True)
def memX(v,q):
    X=np.zeros((len(v),VV+QT)); X[np.arange(len(v)),v]=1; X[np.arange(len(v)),VV+q]=1; return X
def entX(e,q):
    X=np.zeros((len(e),NENT+QT)); X[np.arange(len(e)),e]=1; X[np.arange(len(e)),NENT+q]=1; return X
def train(P,Xf,steps,B,lr,seed):
    rr=np.random.default_rng(seed); mom={k:np.zeros_like(v) for k,v in P.items()}
    for t in range(steps):
        X,y=Xf(rr,B)
        l,g=grad(P,X,y)
        for k in P: mom[k]=0.9*mom[k]+g[k]; P[k]-=lr*mom[k]
    return P
# ---- C / memory+rule core: input (value,qtype) ----
def Cbatch(rr,B):
    v=rr.integers(0,VV,B); q=rr.integers(0,QT,B); y=np.where(q==0,v,np.array([rule(x) for x in v]))
    return memX(v,q),y
PC=train(init(VV+QT,2),Cbatch,4000,128,0.05,2)
# ---- S / static-weights core: input (entity,qtype); memorize facts ----
def Sbatch(rr,B):
    e=rr.integers(0,NENT,B); q=rr.integers(0,QT,B)
    y=np.where(q==0,moons[e],np.array([rule(moons[x]) for x in e]))
    return entX(e,q),y
PS=train(init(NENT+QT,5),Sbatch,8000,128,0.05,5)
def acc_C(P,vvals,q):  # query tax(q=1) given values from memory
    p,_=fwd(P,memX(vvals,np.full(len(vvals),q))); return p.argmax(1)
def acc_S(P,ents,q):
    p,_=fwd(P,entX(ents,np.full(len(ents),q))); return p.argmax(1)
# sanity pre-edit (held-out behavior): C tax-acc over all entities via their true counts
predC=acc_C(PC,moons,1); print(f"pre-edit  C tax-acc={np.mean(predC==np.array([rule(x) for x in moons])):.3f}",flush=True)
predS=acc_S(PS,np.arange(NENT),1); print(f"pre-edit  S tax-acc={np.mean(predS==np.array([rule(x) for x in moons])):.3f}",flush=True)
# ===== EDIT: pick 30 entities, change count to a new value; state ONLY the new count =====
ed=rng.choice(NENT,30,replace=False); newv=np.array([rng.choice([x for x in range(VV) if x!=moons[e]]) for e in ed])
new_tax=np.array([rule(x) for x in newv]); old_tax=np.array([rule(moons[e]) for e in ed])
# C: update memory premise
memC=moons.copy(); memC[ed]=newv
tC=acc_C(PC,memC[ed],1)
# C no-fact control: feed zero value vector (premise removed)
Xnf=np.zeros((30,VV+QT)); Xnf[:,VV+1]=1; nf=fwd(PC,Xnf)[0].argmax(1)
# B: answer-cache. stated fact updates count-answer; tax-answer cached pre-edit -> stale
tB=old_tax.copy()   # cache still returns old derived tax
# S: fine-tune on the STATED fact only (entity,count->newv), then read tax
PSf={k:v.copy() for k,v in PS.items()}; mom={k:np.zeros_like(v) for k,v in PSf.items()}
for _ in range(200):
    X=entX(ed,np.zeros(30,int)); l,g=grad(PSf,X,newv)
    for k in PSf: mom[k]=0.9*mom[k]+g[k]; PSf[k]-=0.05*mom[k]
tS=acc_S(PSf,ed,1)
# S collateral: tax-acc on the 120 NON-edited entities, before vs after the edit fine-tune
non=np.array([e for e in range(NENT) if e not in set(ed)])
col_before=np.mean(acc_S(PS,non,1)==np.array([rule(moons[e]) for e in non]))
col_after =np.mean(acc_S(PSf,non,1)==np.array([rule(moons[e]) for e in non]))
def rate(pred,tgt): return float(np.mean(pred==tgt))
print("\n=== EDIT PROPAGATION TO DERIVED QUANTITY (tax), only the count was stated, ZERO for B/C retrain ===")
print(f"{'arm':28} {'tax=NEW (propagated)':>20} {'tax=OLD (stale/died)':>20}",flush=True)
print(f"{'C  fact-store + rule':28} {rate(tC,new_tax):>20.3f} {rate(tC,old_tax):>20.3f}",flush=True)
print(f"{'B  answer-cache':28} {rate(tB,new_tax):>20.3f} {rate(tB,old_tax):>20.3f}",flush=True)
print(f"{'S  static-weights (FT 200)':28} {rate(tS,new_tax):>20.3f} {rate(tS,old_tax):>20.3f}",flush=True)
print(f"\nC no-fact control (premise removed): tax-acc={rate(nf,new_tax):.3f}  (must be ~chance={1/NCLS:.2f})",flush=True)
print(f"S collateral on 120 untouched entities: tax-acc {col_before:.3f} -> {col_after:.3f}  (drop={col_before-col_after:+.3f})",flush=True)
