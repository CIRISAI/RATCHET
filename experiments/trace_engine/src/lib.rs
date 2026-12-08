//! A GoldWorm-shaped engine that TRACES its MLPs: no per-unit weight is stored. Each byte, every block's units are
//! generated from their index by the trace rule (a fixed hash into two small atom pools) and the token's state.
//!
//! Holon's method (CIRISHolon engine/kernel SPEC.md section 2, adopted, not its code): scalar f32 only, no SIMD, no
//! fused multiply-add, every sum in index order, so the WebAssembly build and the native build of this file give
//! bit-identical outputs; one input, the core, laid out in the order `layout()` states.
//!
//! STORED (the core): byte embedding and output table, position table, layer norms, attention (qkv, proj), and per
//! block the object's shared matrices U, S, S', V and atom pools Az, Ay. GENERATED live: every unit's input and output
//! code. Attention is still stored; tracing it is a later stake.

pub const D: usize = 192;
pub const NL: usize = 6;
pub const NH: usize = 4;
pub const HD: usize = 48;
pub const FF: usize = 768;
pub const VOC: usize = 256;
pub const CTX: usize = 256;
const EPS: f32 = 1e-5;

/// (name, length) in core order, for q (object rank) and atoms (pool size)
pub fn layout(q: usize, atoms: usize) -> Vec<(String, usize)> {
    let mut v = vec![("wte".to_string(), VOC * D), ("wpe".into(), CTX * D), ("lnf_w".into(), D), ("lnf_b".into(), D)];
    for l in 0..NL {
        for (n, len) in [("ln1_w", D), ("ln1_b", D), ("qkv", 3 * D * D), ("proj", D * D), ("ln2_w", D), ("ln2_b", D),
                         ("ut", q * D), ("s", q * D), ("s2", q * D), ("v", D * q), ("az", atoms * q), ("ay", atoms * q)] {
            v.push((format!("{l}.{n}"), len));
        }
    }
    v
}

pub struct Engine {
    q: usize, atoms: usize, core: Vec<f32>, off: Vec<usize>,
    pos: usize, k: Vec<Vec<f32>>, v: Vec<Vec<f32>>, pub logits: Vec<f32>,
}

#[inline]
pub fn sum_dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

#[inline]
pub fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

pub fn ln(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut m = 0f32;
    for a in x { m += a; }
    m /= D as f32;
    let mut var = 0f32;
    for a in x { var += (a - m) * (a - m); }
    var /= D as f32;
    let r = 1.0 / (var + EPS).sqrt();
    (0..D).map(|i| (x[i] - m) * r * w[i] + b[i]).collect()
}

/// exp from add, multiply, floor and an exponent write only (no library call), so every build gives the same bits:
/// x = k ln2 + r, |r| <= ln2/2, exp(r) by its degree-7 Taylor polynomial in Horner order, times 2^k.
#[inline]
pub fn exp_(x: f32) -> f32 {
    if x < -87.3 { return 0.0; }
    if x > 88.7 { return f32::INFINITY; }
    let k = (x * 1.442_695_04_f32 + 0.5).floor();
    let r = (x - k * 0.693_145_75_f32) - k * 1.428_606_8e-6_f32;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * (0.008_333_334 + r * (0.001_388_888_9 + r * 0.000_198_412_7))))));
    let k = k as i32;
    if k < -126 { p * f32::from_bits(((k + 126 + 127) as u32) << 23) * f32::from_bits(1 << 23) }
    else { p * f32::from_bits(((k + 127) as u32) << 23) }
}

/// tanh(y) = 1 - 2 / (exp(2y) + 1)
#[inline]
pub fn tanh_(y: f32) -> f32 {
    1.0 - 2.0 / (exp_(2.0 * y) + 1.0)
}

#[inline]
pub fn gelu(a: f32) -> f32 {
    0.5 * a * (1.0 + tanh_(0.797_884_6_f32 * (a + 0.044715 * a * a * a)))
}

impl Engine {
    pub fn new(core: Vec<f32>, q: usize, atoms: usize) -> Engine {
        let lay = layout(q, atoms);
        let mut off = vec![];
        let mut o = 0;
        for (_, n) in &lay { off.push(o); o += n; }
        assert_eq!(o, core.len(), "core length {} != layout {}", core.len(), o);
        Engine { q, atoms, core, off, pos: 0, k: vec![vec![]; NL], v: vec![vec![]; NL], logits: vec![0f32; VOC] }
    }
    fn t(&self, i: usize, n: usize) -> &[f32] {
        &self.core[self.off[i]..self.off[i] + n]
    }
    pub fn reset(&mut self) {
        self.pos = 0;
        for l in 0..NL { self.k[l].clear(); self.v[l].clear(); }
    }

    /// the trace rule: unit n's code on `side` of block l, generated into out
    pub fn trace(&self, pool: &[f32], l: usize, side: u64, n: usize, out: &mut [f32]) {
        let q = self.q;
        for j in 0..4u64 {
            let h = splitmix(((l as u64) << 40) | (side << 32) | ((n as u64) << 8) | j);
            let row = &pool[(h % self.atoms as u64) as usize * q..][..q];
            let neg = h >> 63 != 0;
            for i in 0..q {
                let r = if neg { -row[i] } else { row[i] };
                out[i] = if j == 0 { r } else { out[i] + r };
            }
        }
    }

    pub fn step(&mut self, byte: u8) {
        let (q, b0) = (self.q, 4);
        let wte = self.t(0, VOC * D);
        let wpe = self.t(1, CTX * D);
        let mut x: Vec<f32> = (0..D).map(|i| wte[byte as usize * D + i] + wpe[self.pos * D + i]).collect();
        for l in 0..NL {
            let bi = b0 + l * 12;
            let h = ln(&x, self.t(bi, D), self.t(bi + 1, D));
            let wq = self.t(bi + 2, 3 * D * D);
            let qkv: Vec<f32> = (0..3 * D).map(|o| sum_dot(&wq[o * D..(o + 1) * D], &h)).collect();
            self.k[l].extend_from_slice(&qkv[D..2 * D]);
            self.v[l].extend_from_slice(&qkv[2 * D..]);
            let n = self.pos + 1;
            let mut o = vec![0f32; D];
            let sc = 1.0 / (HD as f32).sqrt();
            for hh in 0..NH {
                let qh = &qkv[hh * HD..(hh + 1) * HD];
                let mut s: Vec<f32> = (0..n).map(|t| sum_dot(qh, &self.k[l][t * D + hh * HD..t * D + (hh + 1) * HD]) * sc).collect();
                let mut mx = f32::NEG_INFINITY;
                for e in &s { if *e > mx { mx = *e; } }
                let mut z = 0f32;
                for e in s.iter_mut() { *e = exp_(*e - mx); z += *e; }
                for i in 0..HD {
                    let mut acc = 0f32;
                    for t in 0..n { acc += s[t] / z * self.v[l][t * D + hh * HD + i]; }
                    o[hh * HD + i] = acc;
                }
            }
            let wp = self.t(bi + 3, D * D);
            for i in 0..D { x[i] += sum_dot(&wp[i * D..(i + 1) * D], &o); }
            let xh = ln(&x, self.t(bi + 4, D), self.t(bi + 5, D));
            // the object: u = U^T x, s = 1 + S x, h = u*s; a_n = gelu(z_n . h); c = sum_n a_n y_n; out = V (c * (1 + S' x))
            let (ut, sm, s2, vm) = (self.t(bi + 6, q * D), self.t(bi + 7, q * D), self.t(bi + 8, q * D), self.t(bi + 9, D * q));
            let (az, ay) = (self.t(bi + 10, self.atoms * q), self.t(bi + 11, self.atoms * q));
            let hq: Vec<f32> = (0..q).map(|j| sum_dot(&ut[j * D..(j + 1) * D], &xh) * (1.0 + sum_dot(&sm[j * D..(j + 1) * D], &xh))).collect();
            let mut c = vec![0f32; q];
            let (mut zc, mut yc) = (vec![0f32; q], vec![0f32; q]);
            for nn in 0..FF {
                self.trace(az, l, 0, nn, &mut zc);
                let a = gelu(sum_dot(&zc, &hq));
                self.trace(ay, l, 1, nn, &mut yc);
                for j in 0..q { c[j] += a * yc[j]; }
            }
            let e: Vec<f32> = (0..q).map(|j| c[j] * (1.0 + sum_dot(&s2[j * D..(j + 1) * D], &xh))).collect();
            for i in 0..D { x[i] += sum_dot(&vm[i * q..(i + 1) * q], &e); }
        }
        self.pos += 1;
        let hn = ln(&x, self.t(2, D), self.t(3, D));
        let lg: Vec<f32> = { let wte = self.t(0, VOC * D); (0..VOC).map(|c| sum_dot(&wte[c * D..(c + 1) * D], &hn)).collect() };
        self.logits = lg;
    }
}

// ---- WebAssembly surface: the host writes the core into memory returned by `core_buf`, then calls `init`, `step` ----
static mut CORE: Vec<f32> = Vec::new();
static mut ENG: Option<Engine> = None;

#[no_mangle]
pub extern "C" fn core_buf(n: usize) -> *mut f32 {
    unsafe { CORE = vec![0f32; n]; (*std::ptr::addr_of_mut!(CORE)).as_mut_ptr() }
}
#[no_mangle]
pub extern "C" fn init(q: usize, atoms: usize) {
    unsafe { ENG = Some(Engine::new(std::mem::take(&mut *std::ptr::addr_of_mut!(CORE)), q, atoms)); }
}
#[no_mangle]
pub extern "C" fn reset() {
    unsafe { (*std::ptr::addr_of_mut!(ENG)).as_mut().unwrap().reset() }
}
#[no_mangle]
pub extern "C" fn step(byte: u32) -> *const f32 {
    unsafe { let e = (*std::ptr::addr_of_mut!(ENG)).as_mut().unwrap(); e.step(byte as u8); e.logits.as_ptr() }
}
