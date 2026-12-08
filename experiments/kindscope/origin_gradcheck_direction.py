import sys, json, numpy as np
sys.argv=[sys.argv[0]]+sys.argv[1:]
import origin_train as T
src, cond, seed, text, initnpz = sys.argv[1:6]
S=json.load(open(src)); C={c["id"]:c for c in S["conditions"]}[cond]
rng=np.random.default_rng([int(seed), sum(cond.encode())])
m=T.Model(); m.init(rng, 0.02, 1.0)
z=np.load(initnpz)
for i,k in enumerate(z.files): m.w[i][:]=z[k]
m.L.ks_sync(-1)
W=T.Windows(C["data"], open(text,"rb").read(), rng); win=W.draw()
_, g = m.loss_grad(win)
H=T.HEAD
# coordinate checks at several h, same coordinates
coords=[(int(rng.integers(0,H)),) for _ in range(12)]
coords=[(i,int(rng.integers(0,m.w[i].size))) for (i,) in coords]
def fd_coord(i,j,h):
    old=float(m.w[i][j]); vals=[]
    for d in (h,-h):
        m.w[i][j]=old+d
        if i==0: m.w[H][j]=old+d
        m.L.ks_sync(-1); vals.append(-m.nats(win))
    m.w[i][j]=old
    if i==0: m.w[H][j]=old
    m.L.ks_sync(-1); return (vals[0]-vals[1])/(2*h)
for h in (1e-3,1e-2,3e-2,1e-1):
    errs=[]
    for i,j in coords:
        gi=g[i][j]+(g[H][j] if i==0 else 0.0); fd=fd_coord(i,j,h)
        errs.append(abs(fd-gi)/max(1e-4,abs(fd)+abs(gi)))
    print("coord h=%g worst=%.4f median=%.4f"%(h,max(errs),float(np.median(errs))))
# directional check along random direction over all parameters
v=[rng.normal(size=w.shape).astype(np.float32) for w in m.w[:H]]
nv=np.sqrt(sum(float((x.astype(np.float64)**2).sum()) for x in v)); v=[x/nv for x in v]
gv=sum(float((g[i].astype(np.float64)*v[i]).sum()) for i in range(H)) + float((g[H].astype(np.float64)*v[0]).sum())
base=[w.copy() for w in m.w]
for h in (1e-3,1e-2,1e-1):
    vals=[]
    for d in (h,-h):
        for i in range(H): m.w[i][:]=base[i]+d*v[i]
        m.w[H][:]=m.w[0]
        m.L.ks_sync(-1); vals.append(-m.nats(win))
    fd=(vals[0]-vals[1])/(2*h)
    print("direction h=%g fd=%.6g analytic=%.6g rel=%.2e"%(h,fd,gv,abs(fd-gv)/max(1e-12,abs(fd)+abs(gv))))
for i in range(len(m.w)): m.w[i][:]=base[i]
