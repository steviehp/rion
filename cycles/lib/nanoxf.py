"""nanoxf.py -- minimal pre-LN transformer in pure NumPy with hand-written backprop.
One block (single-head causal attention + MLP), token+pos embeddings, 3 LayerNorms, head.
Gradient-checked against finite differences (run this file to verify)."""
import numpy as np

def layernorm_fwd(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True); xc = x - mu
    var = (xc**2).mean(-1, keepdims=True); inv = 1.0/np.sqrt(var+eps)
    xhat = xc*inv; return g*xhat+b, (xhat, inv, g)
def layernorm_bwd(dout, cache):
    xhat, inv, g = cache; D = xhat.shape[-1]
    dg = (dout*xhat).reshape(-1, D).sum(0); db = dout.reshape(-1, D).sum(0)
    dxhat = dout*g
    dx = inv*(dxhat - dxhat.mean(-1, keepdims=True) - xhat*(dxhat*xhat).mean(-1, keepdims=True))
    return dx, dg, db

def softmax(z):
    z = z - z.max(-1, keepdims=True); e = np.exp(z); return e/e.sum(-1, keepdims=True)

class NanoXF:
    def __init__(self, V, T, d, seed=0):
        r = np.random.default_rng(seed); s = 1.0/np.sqrt(d)
        self.V, self.T, self.d = V, T, d
        self.P = {
            "tok": r.standard_normal((V, d))*0.1, "pos": r.standard_normal((T, d))*0.1,
            "Wq": r.standard_normal((d, d))*s, "Wk": r.standard_normal((d, d))*s,
            "Wv": r.standard_normal((d, d))*s, "Wo": r.standard_normal((d, d))*s,
            "g1": np.ones(d), "b1": np.zeros(d), "g2": np.ones(d), "b2": np.zeros(d),
            "W1": r.standard_normal((d, 4*d))*s, "bm1": np.zeros(4*d),
            "W2": r.standard_normal((4*d, d))*s*0.5, "bm2": np.zeros(d),
            "gf": np.ones(d), "bf": np.zeros(d), "head": r.standard_normal((d, V))*s, "bh": np.zeros(V),
        }

    def forward(self, idx, targets):
        P = self.P; B, T = idx.shape; d = self.d
        x = P["tok"][idx] + P["pos"][:T]                       # (B,T,d)
        x1, ln1c = layernorm_fwd(x, P["g1"], P["b1"])
        q = x1@P["Wq"]; k = x1@P["Wk"]; v = x1@P["Wv"]         # (B,T,d)
        scores = np.matmul(q, k.transpose(0,2,1))/np.sqrt(d)   # (B,T,T)
        mask = np.triu(np.ones((T,T), bool), 1)
        scores = np.where(mask, -1e9, scores)
        A = softmax(scores)
        o = np.matmul(A, v)                                    # (B,T,d)
        attn = o@P["Wo"]
        x = x + attn
        x2, ln2c = layernorm_fwd(x, P["g2"], P["b2"])
        hpre = x2@P["W1"] + P["bm1"]; hrelu = np.maximum(0, hpre)
        m = hrelu@P["W2"] + P["bm2"]
        x = x + m
        xf, lnfc = layernorm_fwd(x, P["gf"], P["bf"])
        logits = xf@P["head"] + P["bh"]                        # (B,T,V)
        p = softmax(logits)
        n = B*T
        loss = -np.log(p.reshape(n, -1)[np.arange(n), targets.reshape(n)] + 1e-12).mean()
        self.cache = (idx, targets, x1, ln1c, q, k, v, A, o, x2, ln2c, hpre, hrelu, xf, lnfc, p)
        return loss

    def backward(self):
        P = self.P; idx, targets, x1, ln1c, q, k, v, A, o, x2, ln2c, hpre, hrelu, xf, lnfc, p = self.cache
        B, T = idx.shape; d = self.d; n = B*T
        g = {key: np.zeros_like(P[key]) for key in P}
        dlogits = p.copy().reshape(n, -1); dlogits[np.arange(n), targets.reshape(n)] -= 1
        dlogits = (dlogits/n).reshape(B, T, -1)
        g["head"] = xf.reshape(n, d).T @ dlogits.reshape(n, -1); g["bh"] = dlogits.reshape(n, -1).sum(0)
        dxf = dlogits @ P["head"].T
        dx, g["gf"], g["bf"] = layernorm_bwd(dxf, lnfc)
        # mlp residual
        dm = dx.copy()
        g["W2"] = hrelu.reshape(n, -1).T @ dm.reshape(n, d); g["bm2"] = dm.reshape(n, d).sum(0)
        dhrelu = dm @ P["W2"].T; dhpre = dhrelu*(hpre > 0)
        g["W1"] = x2.reshape(n, d).T @ dhpre.reshape(n, -1); g["bm1"] = dhpre.reshape(n, -1).sum(0)
        dx2 = dhpre @ P["W1"].T
        dxln2, g["g2"], g["b2"] = layernorm_bwd(dx2, ln2c)
        dx = dx + dxln2                       # residual into x (pre-ln2)
        # attention residual
        dattn = dx.copy()
        g["Wo"] = o.reshape(n, d).T @ dattn.reshape(n, d)
        do = dattn @ P["Wo"].T
        dA = np.matmul(do, v.transpose(0,2,1)); dv = np.matmul(A.transpose(0,2,1), do)
        dscores = A*(dA - (dA*A).sum(-1, keepdims=True))
        dscores = dscores/np.sqrt(d)
        dq = np.matmul(dscores, k); dk = np.matmul(dscores.transpose(0,2,1), q)
        g["Wq"] = x1.reshape(n, d).T @ dq.reshape(n, d)
        g["Wk"] = x1.reshape(n, d).T @ dk.reshape(n, d)
        g["Wv"] = x1.reshape(n, d).T @ dv.reshape(n, d)
        dx1 = dq@P["Wq"].T + dk@P["Wk"].T + dv@P["Wv"].T
        dxln1, g["g1"], g["b1"] = layernorm_bwd(dx1, ln1c)
        dx = dx + dxln1                       # residual into embeddings
        # embeddings
        np.add.at(g["tok"], idx, dx)
        g["pos"][:T] += dx.reshape(n, d).reshape(B, T, d).sum(0)
        return g


def gradcheck():
    V, T, d, B = 7, 4, 8, 3
    m = NanoXF(V, T, d, seed=1)
    r = np.random.default_rng(2)
    idx = r.integers(0, V, (B, T)); tgt = r.integers(0, V, (B, T))
    m.forward(idx, tgt); g = m.backward()
    eps = 1e-5; maxerr = 0.0; worst = None
    for key in m.P:
        flat = m.P[key].ravel()
        for _ in range(min(6, flat.size)):
            i = r.integers(0, flat.size)
            old = flat[i]
            flat[i] = old+eps; lp = m.forward(idx, tgt)
            flat[i] = old-eps; lm = m.forward(idx, tgt)
            flat[i] = old
            num = (lp-lm)/(2*eps); ana = g[key].ravel()[i]
            rel = abs(num-ana)/(abs(num)+abs(ana)+1e-12)
            if rel > maxerr: maxerr = rel; worst = key
    print(f"gradcheck max rel err = {maxerr:.2e} (worst: {worst})  -> {'PASS' if maxerr<1e-4 else 'FAIL'}")
    return maxerr


if __name__ == "__main__":
    gradcheck()
