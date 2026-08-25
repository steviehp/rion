"""nano_rion.py -- faithful miniature of src/rion_transformer.py in pure NumPy.
Matches RION's architecture: RMSNorm, RoPE, fused QKV (no bias), SwiGLU FFN, pre-norm blocks,
weight-tied head, residual-scaled init. Hand-written backward, gradient-checked (run to verify)."""
import numpy as np

def silu(x): return x/(1.0+np.exp(-x))
def dsilu(x):
    s=1.0/(1.0+np.exp(-x)); return s*(1.0+x*(1.0-s))
def softmax(z):
    z=z-z.max(-1,keepdims=True); e=np.exp(z); return e/e.sum(-1,keepdims=True)

def rms_fwd(x,w,eps=1e-6):
    ms=(x*x).mean(-1,keepdims=True); r=1.0/np.sqrt(ms+eps); return x*r*w,(x,r,w)
def rms_bwd(dy,cache):
    x,r,w=cache; D=x.shape[-1]
    S=(w*x*dy).sum(-1,keepdims=True)
    dx=w*r*dy - x*(r**3)*S/D
    dw=(dy*x*r).reshape(-1,D).sum(0)
    return dx,dw

def rope_cs(T,hd,theta=10000.0):
    freq=1.0/(theta**(np.arange(0,hd,2)/hd)); ang=np.outer(np.arange(T),freq)  # (T,hd/2)
    return np.cos(ang),np.sin(ang)
def rope_apply(x,cos,sin):  # x: (B,H,T,hd)
    a=x[...,0::2]; b=x[...,1::2]; c=cos[None,None]; s=sin[None,None]
    out=np.empty_like(x); out[...,0::2]=a*c-b*s; out[...,1::2]=a*s+b*c; return out
def rope_bwd(dy,cos,sin):
    da=dy[...,0::2]; db=dy[...,1::2]; c=cos[None,None]; s=sin[None,None]
    dx=np.empty_like(dy); dx[...,0::2]=da*c+db*s; dx[...,1::2]=-da*s+db*c; return dx

class NanoRion:
    def __init__(self,V,T,d,H,L,seed=0,emb_scale=1.0,logit_cap=0.0,mtp=False):
        r=np.random.default_rng(seed); self.V,self.T,self.d,self.H,self.L=V,T,d,H,L
        self.hd=d//H; self.dff=((int(2*(4*d)/3)+15)//16)*16   # SwiGLU width, rounded
        self.emb_scale=float(emb_scale); self.logit_cap=float(logit_cap); self.mtp=bool(mtp)
        sc=0.02; rsc=0.02/np.sqrt(2*L)
        P={"tok": r.standard_normal((V,d))*sc, "wn_final": np.ones(d)}
        for l in range(L):
            P[f"b{l}.wn_a"]=np.ones(d); P[f"b{l}.Wqkv"]=r.standard_normal((d,3*d))*sc
            P[f"b{l}.Wo"]=r.standard_normal((d,d))*rsc
            P[f"b{l}.wn_f"]=np.ones(d)
            P[f"b{l}.Wg"]=r.standard_normal((d,self.dff))*sc
            P[f"b{l}.Wu"]=r.standard_normal((d,self.dff))*sc
            P[f"b{l}.Wd"]=r.standard_normal((self.dff,d))*rsc
        if self.mtp: P["head2"]=r.standard_normal((d,V))*sc   # auxiliary t+2 prediction head
        self.P=P; self.cos,self.sin=rope_cs(T,self.hd)

    def forward(self,idx,targets,weights=None,targets2=None):
        P=self.P; B,T=idx.shape; d,H,hd=self.d,self.H,self.hd
        x=P["tok"][idx]*self.emb_scale           # (B,T,d) scaled input embedding
        caches=[]
        mask=np.triu(np.ones((T,T),bool),1)
        for l in range(self.L):
            a,rc_a=rms_fwd(x,P[f"b{l}.wn_a"])
            qkv=a@P[f"b{l}.Wqkv"]                 # (B,T,3d)
            q,k,v=qkv[...,:d],qkv[...,d:2*d],qkv[...,2*d:]
            def split(z): return z.reshape(B,T,H,hd).transpose(0,2,1,3)
            q=split(q); k=split(k); v=split(v)   # (B,H,T,hd)
            co,si=self.cos[:T],self.sin[:T]; qr=rope_apply(q,co,si); kr=rope_apply(k,co,si)
            sc=np.matmul(qr,kr.transpose(0,1,3,2))/np.sqrt(hd)
            sc=np.where(mask,-1e9,sc); A=softmax(sc)
            o=np.matmul(A,v)                      # (B,H,T,hd)
            om=o.transpose(0,2,1,3).reshape(B,T,d)
            attn=om@P[f"b{l}.Wo"]
            x=x+attn
            f,rc_f=rms_fwd(x,P[f"b{l}.wn_f"])
            g=f@P[f"b{l}.Wg"]; u=f@P[f"b{l}.Wu"]; sg=silu(g); h=sg*u
            m=h@P[f"b{l}.Wd"]
            x=x+m
            caches.append((rc_a,a,q,k,v,qr,kr,A,o,om,rc_f,f,g,u,sg,h))
        xf,rc_final=rms_fwd(x,P["wn_final"])
        logits=xf@P["tok"].T                     # tied head (B,T,V)
        if self.logit_cap>0:
            z=logits/self.logit_cap; tz=np.tanh(z); logits=self.logit_cap*tz; self._capd=1.0-tz*tz
        else:
            self._capd=1.0
        p=softmax(logits); n=B*T
        tl=-np.log(p.reshape(n,-1)[np.arange(n),targets.reshape(n)]+1e-12)
        w=np.ones(n) if weights is None else np.asarray(weights,dtype=float).reshape(n)
        loss=float((w*tl).sum()/(w.sum()+1e-12))
        p2=None
        if self.mtp and targets2 is not None:
            logits2=xf@P["head2"]; p2=softmax(logits2)
            tl2=-np.log(p2.reshape(n,-1)[np.arange(n),targets2.reshape(n)]+1e-12)
            loss=loss+float(tl2.mean())
        self.cache=(idx,targets,caches,rc_final,xf,p,w,p2,targets2); return loss

    def backward(self):
        P=self.P; idx,targets,caches,rc_final,xf,p,w,p2,targets2=self.cache
        B,T=idx.shape; d,H,hd=self.d,self.H,self.hd; n=B*T
        g={k:np.zeros_like(P[k]) for k in P}
        dlog=p.copy().reshape(n,-1); dlog[np.arange(n),targets.reshape(n)]-=1
        if self.logit_cap>0: dlog=dlog*np.asarray(self._capd).reshape(n,-1)
        dlog=(dlog*(w[:,None]/(w.sum()+1e-12))).reshape(B,T,-1)
        g["tok"]+=dlog.reshape(n,-1).T@xf.reshape(n,d)   # head (tied) grad
        dxf=dlog@P["tok"]
        if self.mtp and p2 is not None:
            dlog2=p2.copy().reshape(n,-1); dlog2[np.arange(n),targets2.reshape(n)]-=1; dlog2/=n
            g["head2"]=xf.reshape(n,d).T@dlog2
            dxf=dxf+(dlog2@P["head2"].T).reshape(B,T,d)
        dx,dwn=rms_bwd(dxf,rc_final); g["wn_final"]+=dwn
        for l in reversed(range(self.L)):
            rc_a,a,q,k,v,qr,kr,A,o,om,rc_f,f,gg,u,sg,h=caches[l]
            # ffn residual
            dm=dx
            g[f"b{l}.Wd"]+=h.reshape(n,-1).T@dm.reshape(n,d)
            dh=dm@P[f"b{l}.Wd"].T
            dsg=dh*u; du=dh*sg; dg=dsg*dsilu(gg)
            g[f"b{l}.Wg"]+=f.reshape(n,d).T@dg.reshape(n,-1)
            g[f"b{l}.Wu"]+=f.reshape(n,d).T@du.reshape(n,-1)
            df=dg@P[f"b{l}.Wg"].T+du@P[f"b{l}.Wu"].T
            dxln,dwnf=rms_bwd(df,rc_f); g[f"b{l}.wn_f"]+=dwnf
            dx=dx+dxln
            # attn residual
            dattn=dx
            g[f"b{l}.Wo"]+=om.reshape(n,d).T@dattn.reshape(n,d)
            dom=dattn@P[f"b{l}.Wo"].T
            do=dom.reshape(B,T,H,hd).transpose(0,2,1,3)
            dA=np.matmul(do,v.transpose(0,1,3,2)); dv=np.matmul(A.transpose(0,1,3,2),do)
            dsc=A*(dA-(dA*A).sum(-1,keepdims=True)); dsc=dsc/np.sqrt(hd)
            dqr=np.matmul(dsc,kr); dkr=np.matmul(dsc.transpose(0,1,3,2),qr)
            co,si=self.cos[:T],self.sin[:T]; dq=rope_bwd(dqr,co,si); dk=rope_bwd(dkr,co,si)
            def merge(z): return z.transpose(0,2,1,3).reshape(B,T,d)
            dqkv=np.concatenate([merge(dq),merge(dk),merge(dv)],axis=-1)
            g[f"b{l}.Wqkv"]+=a.reshape(n,d).T@dqkv.reshape(n,3*d)
            da=dqkv@P[f"b{l}.Wqkv"].T
            dxln2,dwna=rms_bwd(da,rc_a); g[f"b{l}.wn_a"]+=dwna
            dx=dx+dxln2
        np.add.at(g["tok"],idx,dx*self.emb_scale) # embedding lookup grad (scaled; adds to tied head grad)
        return g

def gradcheck():
    V,T,d,H,L,B=11,6,16,2,2,3
    m=NanoRion(V,T,d,H,L,seed=1); r=np.random.default_rng(3)
    idx=r.integers(0,V,(B,T)); tgt=r.integers(0,V,(B,T))
    m.forward(idx,tgt); g=m.backward()
    eps=1e-5; mx=0.0; worst=None
    for key in m.P:
        flat=m.P[key].ravel()
        for _ in range(min(5,flat.size)):
            i=r.integers(0,flat.size); old=flat[i]
            flat[i]=old+eps; lp=m.forward(idx,tgt); flat[i]=old-eps; lm=m.forward(idx,tgt); flat[i]=old
            num=(lp-lm)/(2*eps); ana=g[key].ravel()[i]
            rel=abs(num-ana)/(abs(num)+abs(ana)+1e-12)
            if rel>mx: mx=rel; worst=key
    print(f"nano_rion gradcheck max rel err = {mx:.2e} (worst {worst}) -> {'PASS' if mx<1e-4 else 'FAIL'}")
    return mx

if __name__=="__main__":
    gradcheck()
