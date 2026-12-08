//! GoldWorm v6 decode, one byte at a time with a key/value cache, in arms that differ ONLY in how each block's MLP
//! is computed. Every arm uses the same dot kernel, the same attention and the same output table, and counts every
//! matrix entry it reads, so an A/B between arms measures the MLP's computation and nothing else.
//!
//!   Dense        the published weights
//!   Obj          the GEN-1 object: u = U^T x, s = 1 + S x, a = gelu(Z (u*s)), c = Y^T a, s' = 1 + S' x, out = V (c*s')
//!                (static objects have S = S' = 0 and skip reading them)
//!   Skip         PATH-1's router picks the top `frac` of each block's units from the state entering the block;
//!                the others are zero (or their FIT mean, folded into one precomputed vector)
use crate::{read_safetensors, Tensor};
use std::collections::HashMap;

pub const D: usize = 192;
pub const NL: usize = 6;
pub const NH: usize = 4;
pub const HD: usize = 48;
pub const FF: usize = 768;
pub const VOC: usize = 256;
pub const CTX: usize = 256;
const EPS: f32 = 1e-5;

fn f(t: &HashMap<String, Tensor>, k: &str) -> Vec<f32> {
    t.get(k).unwrap_or_else(|| panic!("no tensor {k}")).to_f32()
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for i in 0..ra.len() {
        s += ra[i] * rb[i];
    }
    s
}

#[inline]
fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

/// y = W x, W row-major [out][in]; counts out*in reads
fn mv(w: &[f32], x: &[f32], out: usize, reads: &mut u64) -> Vec<f32> {
    let n = x.len();
    *reads += (out * n) as u64;
    (0..out).map(|o| dot(&w[o * n..(o + 1) * n], x)).collect()
}

fn ln(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let m = x.iter().sum::<f32>() / x.len() as f32;
    let v = x.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (v + EPS).sqrt();
    x.iter().enumerate().map(|(i, a)| (a - m) * r * w[i] + b[i]).collect()
}

#[inline]
fn gelu(a: f32) -> f32 {
    0.5 * a * (1.0 + (0.797_884_6_f32 * (a + 0.044715 * a * a * a)).tanh())
}

pub struct Blk {
    ln1w: Vec<f32>, ln1b: Vec<f32>, qkv: Vec<f32>, proj: Vec<f32>, ln2w: Vec<f32>, ln2b: Vec<f32>,
    fc: Vec<f32>, mpt: Vec<f32>, // mp transposed: [FF][D], a unit's output column as a row
}

pub struct ObjB {
    q: usize, live: bool, ut: Vec<f32>, s: Vec<f32>, s2: Vec<f32>, z: Vec<f32>, y: Vec<f32>, v: Vec<f32>,
    // traced: no per-unit codes; atom pools [atoms][q] and the block index for the trace rule
    l: usize, atoms: usize, az: Vec<f32>, ay: Vec<f32>,
}

#[inline]
fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

/// The trace rule: unit n's code on `side` of block l, generated live into `out` (j = 0..3 in order).
#[inline]
fn trace_code(pool: &[f32], atoms: usize, q: usize, l: usize, side: u64, n: usize, out: &mut [f32]) {
    for j in 0..4u64 {
        let h = splitmix(((l as u64) << 40) | (side << 32) | ((n as u64) << 8) | j);
        let row = &pool[(h % atoms as u64) as usize * q..][..q];
        if j == 0 {
            if h >> 63 == 0 { out.copy_from_slice(row) } else { for i in 0..q { out[i] = -row[i] } }
        } else if h >> 63 == 0 {
            for i in 0..q { out[i] += row[i] }
        } else {
            for i in 0..q { out[i] -= row[i] }
        }
    }
}
pub struct SkipB { at: Vec<f32>, bm: Vec<f32>, pnorm: Vec<f32>, mpmu: Vec<f32>, mu: Vec<f32> }

pub enum Arm {
    Dense,
    Obj(Vec<ObjB>),
    Skip { blocks: Vec<SkipB>, frac: f32, mean_fill: bool },
}

pub struct Gw {
    wte: Vec<f32>, wpe: Vec<f32>, lnfw: Vec<f32>, lnfb: Vec<f32>, pub b: Vec<Blk>,
}

pub struct St {
    pub pos: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl Gw {
    pub fn load(path: &str) -> Gw {
        let t = read_safetensors(path, &[""]);
        let b = (0..NL)
            .map(|l| {
                let p = |n: &str| f(&t, &format!("blocks.{l}.{n}"));
                let mp = p("mlp.proj.weight");
                let mut mpt = vec![0f32; FF * D];
                for i in 0..D {
                    for n in 0..FF {
                        mpt[n * D + i] = mp[i * FF + n];
                    }
                }
                Blk { ln1w: p("ln1.weight"), ln1b: p("ln1.bias"), qkv: p("attn.qkv.weight"), proj: p("attn.proj.weight"),
                      ln2w: p("ln2.weight"), ln2b: p("ln2.bias"), fc: p("mlp.fc.weight"), mpt }
            })
            .collect();
        Gw { wte: f(&t, "wte.weight"), wpe: f(&t, "wpe.weight"), lnfw: f(&t, "ln_f.weight"), lnfb: f(&t, "ln_f.bias"), b }
    }
    pub fn state(&self) -> St {
        St { pos: 0, k: vec![Vec::new(); NL], v: vec![Vec::new(); NL] }
    }

    /// one byte; returns logits; adds matrix entries read to `reads`
    pub fn step(&self, arm: &Arm, st: &mut St, byte: u8, reads: &mut u64) -> Vec<f32> {
        let mut x: Vec<f32> = (0..D).map(|i| self.wte[byte as usize * D + i] + self.wpe[st.pos * D + i]).collect();
        for l in 0..NL {
            let b = &self.b[l];
            let h = ln(&x, &b.ln1w, &b.ln1b);
            let qkv = mv(&b.qkv, &h, 3 * D, reads);
            st.k[l].extend_from_slice(&qkv[D..2 * D]);
            st.v[l].extend_from_slice(&qkv[2 * D..]);
            let n = st.pos + 1;
            let mut o = vec![0f32; D];
            let sc = 1.0 / (HD as f32).sqrt();
            for hh in 0..NH {
                let q = &qkv[hh * HD..(hh + 1) * HD];
                let mut s: Vec<f32> = (0..n).map(|t| dot(q, &st.k[l][t * D + hh * HD..t * D + (hh + 1) * HD]) * sc).collect();
                let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut z = 0f32;
                for e in s.iter_mut() {
                    *e = (*e - mx).exp();
                    z += *e;
                }
                for t in 0..n {
                    axpy(&mut o[hh * HD..(hh + 1) * HD], s[t] / z, &st.v[l][t * D + hh * HD..t * D + (hh + 1) * HD]);
                }
            }
            let a = mv(&b.proj, &o, D, reads);
            for i in 0..D {
                x[i] += a[i];
            }
            let xh = ln(&x, &b.ln2w, &b.ln2b);
            let m = match arm {
                Arm::Dense => {
                    let g: Vec<f32> = mv(&b.fc, &xh, FF, reads).into_iter().map(gelu).collect();
                    let mut out = vec![0f32; D];
                    for nn in 0..FF {
                        axpy(&mut out, g[nn], &b.mpt[nn * D..(nn + 1) * D]);
                    }
                    *reads += (FF * D) as u64;
                    out
                }
                Arm::Obj(ob) => obj_mlp(&ob[l], &xh, reads),
                Arm::Skip { blocks, frac, mean_fill } => {
                    // the router reads the state ENTERING the block (its ln1 output, h), as PATH-1 fitted it
                    let sb = &blocks[l];
                    let mut hb = h.clone();
                    hb.push(1.0);
                    let r = mv(&sb.at, &hb, 32, reads);
                    let mut score: Vec<(f32, usize)> = (0..FF)
                        .map(|nn| {
                            let mut s = 0f32;
                            for j in 0..32 {
                                s += r[j] * sb.bm[j * FF + nn];
                            }
                            (s.max(0.0) * sb.pnorm[nn], nn)
                        })
                        .collect();
                    *reads += (32 * FF) as u64;
                    let k = ((*frac * FF as f32).round() as usize).clamp(1, FF);
                    score.select_nth_unstable_by(k - 1, |a, b| b.0.partial_cmp(&a.0).unwrap());
                    let mut out = if *mean_fill { sb.mpmu.clone() } else { vec![0f32; D] };
                    for &(_, nn) in &score[..k] {
                        let g = gelu(dot(&b.fc[nn * D..(nn + 1) * D], &xh));
                        let c = if *mean_fill { g - sb.mu[nn] } else { g };
                        axpy(&mut out, c, &b.mpt[nn * D..(nn + 1) * D]);
                    }
                    *reads += (2 * k * D) as u64;
                    out
                }
            };
            for i in 0..D {
                x[i] += m[i];
            }
        }
        st.pos += 1;
        let hn = ln(&x, &self.lnfw, &self.lnfb);
        mv(&self.wte, &hn, VOC, reads)
    }
}

fn obj_mlp(o: &ObjB, x: &[f32], reads: &mut u64) -> Vec<f32> {
    let q = o.q;
    let u = mv(&o.ut, x, q, reads);
    let (s, s2) = if o.live { (mv(&o.s, x, q, reads), mv(&o.s2, x, q, reads)) } else { (vec![0f32; q], vec![0f32; q]) };
    let h: Vec<f32> = (0..q).map(|j| u[j] * (1.0 + s[j])).collect();
    let mut c = vec![0f32; q];
    if o.atoms > 0 {
        let (mut zc, mut yc) = (vec![0f32; q], vec![0f32; q]);
        for nn in 0..FF {
            trace_code(&o.az, o.atoms, q, o.l, 0, nn, &mut zc);
            let a = gelu(dot(&zc, &h));
            trace_code(&o.ay, o.atoms, q, o.l, 1, nn, &mut yc);
            axpy(&mut c, a, &yc);
        }
        *reads += (8 * FF * q) as u64; // atom entries touched (the distinct entries are 2 * atoms * q)
    } else {
        for nn in 0..FF {
            let a = gelu(dot(&o.z[nn * q..(nn + 1) * q], &h));
            axpy(&mut c, a, &o.y[nn * q..(nn + 1) * q]);
        }
        *reads += (2 * FF * q) as u64;
    }
    let e: Vec<f32> = (0..q).map(|j| c[j] * (1.0 + s2[j])).collect();
    mv(&o.v, &e, D, reads)
}

pub fn load_obj(t: &HashMap<String, Tensor>, name: &str, live: bool) -> Vec<ObjB> {
    (0..NL)
        .map(|l| {
            let g = |k: &str| f(t, &format!("{name}.{l}.{k}"));
            let ut = g("ut");
            let q = ut.len() / D;
            if t.contains_key(&format!("{name}.{l}.az")) {
                let az = g("az");
                ObjB { q, live, ut, s: g("s"), s2: g("s2"), z: vec![], y: vec![], v: g("v"), l, atoms: az.len() / q, az, ay: g("ay") }
            } else {
                ObjB { q, live, ut, s: g("s"), s2: g("s2"), z: g("z"), y: g("y"), v: g("v"), l, atoms: 0, az: vec![], ay: vec![] }
            }
        })
        .collect()
}

pub fn load_skip(t: &HashMap<String, Tensor>) -> Vec<SkipB> {
    (0..NL)
        .map(|l| {
            let g = |k: &str| f(t, &format!("skip.{l}.{k}"));
            SkipB { at: g("at"), bm: g("bm"), pnorm: g("pnorm"), mpmu: g("mpmu"), mu: g("mu") }
        })
        .collect()
}
