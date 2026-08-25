"""
cycle69_merge_test.py -- THE MERGE TEST (cycle67 x cycle68), and its NEGATIVE result.
Hypothesis (data-motivated): the depth ceiling in cycle68c (held-out rating 0.65) can be lifted by replacing
one-shot recompute with ITERATIVE recompute + re-discretization (the cycle67 mechanism). Three param-matched
arms, same data / same held-out combos / same chain:
  A one-shot shallow (1 hidden layer, = 68c baseline)
  B one-shot DEEP   (4 hidden layers, NO re-discretization)  <- the control that decides attribution
  C iterative + re-discretization (shared body, softmax fed back each step, step-id; iterative BPTT)
Pre-registered bar: credit the mechanism ONLY if C > B (else any lift is just 'more depth').

RESULT (2026-06-15, iterative-BPTT gradcheck PASS 2.0e-7; single seed; params A=B=2890, C=2650):
  held-out by depth (1..4):
    A 0.990 0.960 0.707 0.620
    B 1.000 0.980 0.893 0.770
    C 1.000 0.980 0.877 0.723
  At depth4: A 0.620 < C 0.723 < B 0.770.  C < B  => HYPOTHESIS FALSIFIED.
VERDICT: the depth ceiling is lifted by COMPUTATIONAL DEPTH, not by re-discretization -- a plain deep
one-shot net beats the cycle67-mechanism iterative model. The control (Arm B) prevented a false positive:
without it, C 0.72 > A 0.62 would have read as 'iteration breaks the ceiling / the branches merge'. They do
NOT merge. cycle67's re-discretization won on a HOMOGENEOUS repeated-composition-under-noise task; it does
not transfer to HETEROGENEOUS chain recomputation. The 67<->68 symmetry was partly imposed by framing.
CAVEATS: single seed; B vs C (0.77 vs 0.72) is close (could be noise) but the bar was C>>B (0.90+), missed
either way; C has ~8% fewer params; this is ONE iterative instantiation, so 'iteration can't help here' is
too strong -- 'this re-discretization merge doesn't beat depth-matched one-shot' is the claim.

Run (sandbox): python3 cycles/cycle69_merge_test.py
"""
import numpy as np
NV,QT,NCLS=10,4,10
rng=np.random.default_rng(0)
def r1(a): return (3*a+1)%NCLS
def r2(t,b): return (t*(b+1)+b)%NCLS
def r3(c,bd): return ((c+1)*(bd+1))%NCLS
def r4(pf,a,c): return ((pf+1)*(a+1)+c)%NCLS
def chain(a,b,c):
    t=r1(a); bd=r2(t,b); pf=r3(c,bd); rt=r4(pf,a,c); return [t,bd,pf,rt]
def relu(z): return np.maximum(0,z)
def smax(z): z=z-z.max(-1,keepdims=True); e=np.exp(z); return e/e.sum(-1,keepdims=True)
trip=np.array([(a,b,c) for a in range(NV) for b in range(NV) for c in range(NV)])
perm=rng.permutation(len(trip)); seen=trip[perm[:700]]; held=trip[perm[700:]]
oh=lambda i,n: np.eye(n)[i]
def facts_vec(a,b,c): return np.concatenate([oh(a,NV),oh(b,NV),oh(c,NV)],1)

# ---------- Arm A / B : one-shot MLP, L hidden layers ----------
def mlp_init(din,Hs,seed):
    r=np.random.default_rng(seed); P={}; d=din
    for i,h in enumerate(Hs): P[f"W{i}"]=r.standard_normal((d,h))*np.sqrt(2/d); P[f"b{i}"]=np.zeros(h); d=h
    P["Wo"]=r.standard_normal((d,NCLS))*np.sqrt(1/d); P["bo"]=np.zeros(NCLS); return P,len(Hs)
def mlp_fwd(P,X,L):
    cache=[X]; h=X
    for i in range(L): z=h@P[f"W{i}"]+P[f"b{i}"]; h=relu(z); cache.append((z,h))
    return smax(h@P["Wo"]+P["bo"]),cache
def mlp_grad(P,X,y,L):
    p,cache=mlp_fwd(P,X,L); n=len(y); loss=-np.log(p[np.arange(n),y]+1e-12).mean()
    g={k:np.zeros_like(v) for k,v in P.items()}
    dz=p.copy(); dz[np.arange(n),y]-=1; dz/=n
    hlast=cache[-1][1] if L>0 else X
    g["Wo"]=hlast.T@dz; g["bo"]=dz.sum(0); dh=dz@P["Wo"].T
    for i in range(L-1,-1,-1):
        z,h=cache[i+1]; hprev=cache[i] if i==0 else cache[i][1]
        hprev=X if i==0 else cache[i][1]
        dzi=dh*(z>0); g[f"W{i}"]=hprev.T@dzi; g[f"b{i}"]=dzi.sum(0); dh=dzi@P[f"W{i}"].T
    return loss,g
def Xq(tr,q): return np.concatenate([facts_vec(tr[:,0],tr[:,1],tr[:,2]),oh(np.full(len(tr),q),QT)],1)
def train_mlp(P,L,steps,lr,seed):
    rr=np.random.default_rng(seed); mom={k:np.zeros_like(v) for k,v in P.items()}
    for t in range(steps):
        idx=rr.integers(0,700,256); q=rr.integers(0,QT,256); tr=seen[idx]
        y=np.array([chain(*tr[i])[q[i]] for i in range(256)])
        _,g=mlp_grad(P,Xq(tr,q),y,L)
        for k in P: mom[k]=0.9*mom[k]+g[k]; P[k]-=lr*mom[k]
    return P
def acc_mlp(P,tr,q,L):
    pred=mlp_fwd(P,Xq(tr,q),L)[0].argmax(1); tgt=np.array([chain(*tr[i])[q] for i in range(len(tr))])
    return float((pred==tgt).mean())

# ---------- Arm C : iterative shared body + re-discretization ----------
DINc=NCLS+3*NV+QT   # [value-dist, a,b,c, step-id]
def ic_init(H,seed):
    r=np.random.default_rng(seed)
    return {"W1":r.standard_normal((DINc,H))*np.sqrt(2/DINc),"b1":np.zeros(H),
            "W2":r.standard_normal((H,NCLS))*np.sqrt(1/H),"b2":np.zeros(NCLS)}
def ic_run(P,fv,q):           # run q+1 steps; return final dist + caches
    B=fv.shape[0]; s=np.full((B,NCLS),1/NCLS); caches=[]
    for t in range(q+1):
        x=np.concatenate([s,fv,np.tile(oh(t,QT),(B,1))],1)
        z1=x@P["W1"]+P["b1"]; h=relu(z1); z2=h@P["W2"]+P["b2"]; s=smax(z2)
        caches.append((x,z1,h,s))
    return s,caches
def ic_grad(P,fv,q,y):
    s,caches=ic_run(P,fv,q); n=len(y); loss=-np.log(s[np.arange(n),y]+1e-12).mean()
    g={k:np.zeros_like(v) for k,v in P.items()}; carry=None
    for t in range(q,-1,-1):
        x,z1,h,sout=caches[t]
        if t==q: dz2=sout.copy(); dz2[np.arange(n),y]-=1; dz2/=n
        else:    dz2=sout*(carry-(carry*sout).sum(-1,keepdims=True))
        g["W2"]+=h.T@dz2; g["b2"]+=dz2.sum(0)
        dh=dz2@P["W2"].T; dz1=dh*(z1>0)
        g["W1"]+=x.T@dz1; g["b1"]+=dz1.sum(0)
        carry=(dz1@P["W1"].T)[:,:NCLS]    # grad into the value-dist fed from previous step
    return loss,g
# gradcheck Arm C
P=ic_init(48,1); rr=np.random.default_rng(2); idx=rr.integers(0,700,6); tr=seen[idx]; q=3
fv=facts_vec(tr[:,0],tr[:,1],tr[:,2]); y=np.array([chain(*tr[i])[q] for i in range(6)])
_,g=ic_grad(P,fv,q,y); mx=0; eps=1e-5
for k in P:
    fl=P[k].ravel()
    for _ in range(6):
        i=rr.integers(0,fl.size); o=fl[i]
        fl[i]=o+eps; lp,_=ic_grad(P,fv,q,y); fl[i]=o-eps; lm,_=ic_grad(P,fv,q,y); fl[i]=o
        mx=max(mx,abs((lp-lm)/(2*eps)-g[k].ravel()[i])/(abs((lp-lm)/(2*eps))+1e-12))
print(f"Arm C iterative-BPTT gradcheck={mx:.1e} {'PASS' if mx<1e-4 else 'FAIL'}",flush=True)
def train_ic(P,steps,lr,seed):
    rr=np.random.default_rng(seed); mom={k:np.zeros_like(v) for k,v in P.items()}
    for t in range(steps):
        q=int(rr.integers(0,QT)); idx=rr.integers(0,700,256); tr=seen[idx]
        fv=facts_vec(tr[:,0],tr[:,1],tr[:,2]); y=np.array([chain(*tr[i])[q] for i in range(256)])
        _,g=ic_grad(P,fv,q,y)
        for k in P: mom[k]=0.9*mom[k]+g[k]; P[k]-=lr*mom[k]
    return P
def acc_ic(P,tr,q):
    fv=facts_vec(tr[:,0],tr[:,1],tr[:,2]); pred=ic_run(P,fv,q)[0].argmax(1)
    tgt=np.array([chain(*tr[i])[q] for i in range(len(tr))]); return float((pred==tgt).mean())

PA,_=mlp_init(3*NV+QT,[64],10);     PA=train_mlp(PA,1,12000,0.05,10)
PB,_=mlp_init(3*NV+QT,[24,24,24,24],11); PB=train_mlp(PB,4,16000,0.05,11)
PC=ic_init(48,12); PC=train_ic(PC,16000,0.05,12)
npar=lambda P: sum(v.size for v in P.values())
print(f"params  A(1L)={npar(PA)}  B(4L)={npar(PB)}  C(iter)={npar(PC)}\n",flush=True)
print("HELD-OUT accuracy by depth:")
print(f"{'depth':>6} {'A 1-shot':>9} {'B deep':>8} {'C iter+redisc':>14}",flush=True)
for q,nm in [(0,'tax'),(1,'budget'),(2,'profit'),(3,'rating')]:
    print(f"{q+1:>6} {acc_mlp(PA,held,q,1):>9.3f} {acc_mlp(PB,held,q,4):>8.3f} {acc_ic(PC,held,q):>14.3f}",flush=True)
print("\nBar: C>>B at depth4 => re-discretization breaks the ceiling. C~=B => it was just depth. C~=A => null.",flush=True)
