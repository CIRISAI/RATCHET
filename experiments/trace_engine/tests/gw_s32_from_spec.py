# S32 written from SPEC_GOLDWORM section 9's rule and RATCHET trace_engine's layout (d60123e7), not from Holon's code.
import numpy as np, hashlib, sys
M=np.uint64(0xFFFFFFFFFFFFFFFF)
def mix(z):
    z=(z^(z>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9); z=(z^(z>>np.uint64(27)))*np.uint64(0x94D049BB133111EB); return z^(z>>np.uint64(31))
def at(seed,n):
    with np.errstate(over='ignore'): return mix(np.uint64(seed)+n*np.uint64(0x9E3779B97F4A7C15))
with np.errstate(over='ignore'):
    assert int(at(0,np.uint64(1)))==0xE220A8397B1DCDAF and int(at(0,np.uint64(2)))==0x6E789E6AA1B965F4
D,NL,VOC,CTX=192,6,256,256
def layout(q,a):
    v=[("wte",VOC*D),("wpe",CTX*D),("lnf_w",D),("lnf_b",D)]
    for l in range(NL):
        for n,ln in [("ln1_w",D),("ln1_b",D),("qkv",3*D*D),("proj",D*D),("ln2_w",D),("ln2_b",D),("ut",q*D),("s",q*D),("s2",q*D),("v",D*q),("az",a*q),("ay",a*q)]:
            v.append((f"{l}.{n}",ln))
    return v
SEED=0x474F4C44574F524D
q,a=int(sys.argv[1]),int(sys.argv[2]); out=[]
for k,(name,ln) in enumerate(layout(q,a)):
    i=np.arange(ln,dtype=np.uint64)
    with np.errstate(over='ignore'):
        m=at(SEED,(np.uint64(k)<<np.uint64(32))|i)>>np.uint64(40)
    v=(m.astype(np.float32)*np.float32(2.0**-23))-np.float32(1.0)
    base=name.split(".")[-1]
    if base in("wte","wpe","az","ay"): x=v*np.float32(2**-2)
    elif base in("qkv","proj","ut","v"): x=v*np.float32(2**-3)
    elif base in("s","s2") or base.endswith("_b"): x=v*np.float32(2**-5)
    elif base.endswith("_w"): x=np.float32(1.0)+v*np.float32(2**-3)
    else: raise SystemExit(name)
    out.append(x.astype(np.float32))
c=np.concatenate(out).astype('<f4'); c.tofile(sys.argv[3]); print(c.size, hashlib.sha256(c.tobytes()).hexdigest())
