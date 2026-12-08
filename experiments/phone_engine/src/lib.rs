//! Qwen3.5-0.8B, text only, written from the reference implementation
//! (transformers `models/qwen3_5/modeling_qwen3_5.py`) and the checkpoint's own tensor layout.
//!
//! This is the REFEREE lane: float32 everywhere, every sum in a stated order (index order, accumulated in f64),
//! one token at a time (the recurrent form of the linear-attention layers). It is the lane every faster lane
//! (quantised, aarch64, speculative) is held to. It is not meant to be fast.

pub mod gw;

use std::collections::HashMap;
use std::fs;

pub const D: usize = 1024; // hidden size
pub const NL: usize = 24; // layers
pub const FF: usize = 3584; // MLP width
pub const V: usize = 248320; // vocabulary
pub const EPS: f32 = 1e-6;
// full attention (every 4th layer)
pub const NH: usize = 8;
pub const NKV: usize = 2;
pub const HD: usize = 256;
pub const ROT: usize = 64; // partial_rotary_factor 0.25 of 256
pub const ROPE_THETA: f64 = 10_000_000.0;
// linear attention (Gated DeltaNet)
pub const LH: usize = 16; // key heads = value heads
pub const LK: usize = 128; // key head dim
pub const LV: usize = 128; // value head dim
pub const CONV: usize = 4;
pub const KEY_DIM: usize = LH * LK; // 2048
pub const VAL_DIM: usize = LH * LV; // 2048
pub const CONV_DIM: usize = 2 * KEY_DIM + VAL_DIM; // 6144

pub fn is_full(layer: usize) -> bool {
    layer % 4 == 3
}

/// A tensor kept as stored: bf16 as raw u16 (converted on read, exactly), or f32.
pub enum Store {
    Bf16(Vec<u16>),
    F32(Vec<f32>),
}

pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Store,
}

impl Tensor {
    #[inline]
    pub fn get(&self, i: usize) -> f32 {
        match &self.data {
            Store::Bf16(v) => f32::from_bits((v[i] as u32) << 16),
            Store::F32(v) => v[i],
        }
    }
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn to_f32(&self) -> Vec<f32> {
        (0..self.len()).map(|i| self.get(i)).collect()
    }
}

pub fn read_safetensors(path: &str, prefix_keep: &[&str]) -> HashMap<String, Tensor> {
    let raw = fs::read(path).expect("read weights");
    let n = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let head: serde_json::Value = serde_json::from_slice(&raw[8..8 + n]).unwrap();
    let base = 8 + n;
    let mut out = HashMap::new();
    for (name, t) in head.as_object().unwrap() {
        if name == "__metadata__" || !prefix_keep.iter().any(|p| name.starts_with(p)) {
            continue;
        }
        let shape: Vec<usize> = t["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let off = t["data_offsets"].as_array().unwrap();
        let (a, b) = (off[0].as_u64().unwrap() as usize + base, off[1].as_u64().unwrap() as usize + base);
        let bytes = &raw[a..b];
        let data = match t["dtype"].as_str().unwrap() {
            "BF16" => Store::Bf16(bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()),
            "F32" => Store::F32(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
            d => panic!("dtype {d} for {name}"),
        };
        out.insert(name.clone(), Tensor { shape, data });
    }
    out
}

/// y[o] = sum_i w[o, i] x[i], w row-major [out, in]; sum in index order, in f64.
pub fn matvec(w: &Tensor, x: &[f32], out_dim: usize) -> Vec<f32> {
    let n = x.len();
    assert_eq!(w.len(), out_dim * n);
    let mut y = vec![0f32; out_dim];
    match &w.data {
        Store::Bf16(v) => {
            for o in 0..out_dim {
                let row = &v[o * n..(o + 1) * n];
                let mut s = 0f64;
                for i in 0..n {
                    s += f32::from_bits((row[i] as u32) << 16) as f64 * x[i] as f64;
                }
                y[o] = s as f32;
            }
        }
        Store::F32(v) => {
            for o in 0..out_dim {
                let row = &v[o * n..(o + 1) * n];
                let mut s = 0f64;
                for i in 0..n {
                    s += row[i] as f64 * x[i] as f64;
                }
                y[o] = s as f32;
            }
        }
    }
    y
}

fn rms(x: &[f32]) -> f32 {
    let mut s = 0f64;
    for v in x {
        s += (*v as f64) * (*v as f64);
    }
    (1.0 / ((s / x.len() as f64) as f32 + EPS).sqrt()) as f32
}

/// Qwen3_5RMSNorm: x * rsqrt(mean x² + eps) * (1 + w), the weight zero-centred.
pub fn rmsnorm1p(x: &[f32], w: &Tensor) -> Vec<f32> {
    let r = rms(x);
    x.iter().enumerate().map(|(i, v)| v * r * (1.0 + w.get(i))).collect()
}

/// Qwen3_5RMSNormGated: (x * rsqrt(mean x² + eps)) * w * silu(z), the weight plain.
pub fn rmsnorm_gated(x: &[f32], w: &Tensor, z: &[f32]) -> Vec<f32> {
    let r = rms(x);
    x.iter().enumerate().map(|(i, v)| (v * r) * w.get(i) * silu(z[i])).collect()
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn l2norm(x: &mut [f32]) {
    let mut s = 0f64;
    for v in x.iter() {
        s += (*v as f64) * (*v as f64);
    }
    let inv = 1.0 / ((s as f32) + 1e-6).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

pub struct Model {
    pub w: HashMap<String, Tensor>,
    pub fault: Option<String>, // a planted fault, for the gate that must catch it
}

/// What one sequence carries between tokens.
pub struct State {
    pub pos: usize,
    conv: Vec<Vec<f32>>,     // per linear layer: the last CONV-1 inputs, [CONV-1][CONV_DIM]
    rec: Vec<Vec<f32>>,      // per linear layer: [LH][LK][LV]
    kcache: Vec<Vec<f32>>,   // per full layer: [pos][NKV][HD]
    vcache: Vec<Vec<f32>>,
}

impl Model {
    pub fn load(path: &str) -> Model {
        Model { w: read_safetensors(path, &["model.language_model."]), fault: None }
    }
    fn t(&self, name: &str) -> &Tensor {
        self.w.get(&format!("model.language_model.{name}")).unwrap_or_else(|| panic!("no tensor {name}"))
    }
    pub fn new_state(&self) -> State {
        State {
            pos: 0,
            conv: (0..NL).map(|_| vec![0f32; (CONV - 1) * CONV_DIM]).collect(),
            rec: (0..NL).map(|_| vec![0f32; LH * LK * LV]).collect(),
            kcache: (0..NL).map(|_| Vec::new()).collect(),
            vcache: (0..NL).map(|_| Vec::new()).collect(),
        }
    }

    /// One token. Returns the logits, and (if asked) the state after every layer.
    pub fn step(&self, st: &mut State, token: u32, keep: bool) -> (Vec<f32>, Vec<Vec<f32>>) {
        let emb = self.t("embed_tokens.weight");
        let mut h: Vec<f32> = (0..D).map(|i| emb.get(token as usize * D + i)).collect();
        let mut kept = vec![];
        if keep {
            kept.push(h.clone());
        }
        for l in 0..NL {
            let x = rmsnorm1p(&h, self.t(&format!("layers.{l}.input_layernorm.weight")));
            let a = if is_full(l) { self.full_attn(l, st, &x) } else { self.linear_attn(l, st, &x) };
            for i in 0..D {
                h[i] += a[i];
            }
            let x = rmsnorm1p(&h, self.t(&format!("layers.{l}.post_attention_layernorm.weight")));
            let g = matvec(self.t(&format!("layers.{l}.mlp.gate_proj.weight")), &x, FF);
            let u = matvec(self.t(&format!("layers.{l}.mlp.up_proj.weight")), &x, FF);
            let m: Vec<f32> = (0..FF).map(|i| silu(g[i]) * u[i]).collect();
            let dn = matvec(self.t(&format!("layers.{l}.mlp.down_proj.weight")), &m, D);
            for i in 0..D {
                h[i] += dn[i];
            }
            if keep {
                kept.push(h.clone());
            }
        }
        st.pos += 1;
        let hn = rmsnorm1p(&h, self.t("norm.weight"));
        if keep {
            // the reference's last hidden state is after the final norm
            *kept.last_mut().unwrap() = hn.clone();
        }
        (matvec(emb, &hn, V), kept)
    }

    fn linear_attn(&self, l: usize, st: &mut State, x: &[f32]) -> Vec<f32> {
        let p = |n: &str| format!("layers.{l}.linear_attn.{n}");
        let qkv = matvec(self.t(&p("in_proj_qkv.weight")), x, CONV_DIM);
        let z = matvec(self.t(&p("in_proj_z.weight")), x, VAL_DIM);
        let b = matvec(self.t(&p("in_proj_b.weight")), x, LH);
        let a = matvec(self.t(&p("in_proj_a.weight")), x, LH);
        // causal depthwise conv over [the last CONV-1 inputs, this one], then silu
        let cw = self.t(&p("conv1d.weight")); // [CONV_DIM][1][CONV]
        let cs = &mut st.conv[l];
        let mut mixed = vec![0f32; CONV_DIM];
        for c in 0..CONV_DIM {
            let mut s = 0f64;
            for j in 0..CONV - 1 {
                s += cw.get(c * CONV + j) as f64 * cs[j * CONV_DIM + c] as f64;
            }
            s += cw.get(c * CONV + CONV - 1) as f64 * qkv[c] as f64;
            mixed[c] = silu(s as f32);
        }
        // shift the conv window
        for j in 0..CONV - 2 {
            for c in 0..CONV_DIM {
                cs[j * CONV_DIM + c] = cs[(j + 1) * CONV_DIM + c];
            }
        }
        cs[(CONV - 2) * CONV_DIM..(CONV - 1) * CONV_DIM].copy_from_slice(&qkv);
        let alog = self.t(&p("A_log"));
        let dtb = self.t(&p("dt_bias"));
        let mut out = vec![0f32; VAL_DIM];
        let s = &mut st.rec[l];
        for hh in 0..LH {
            let mut q = mixed[hh * LK..(hh + 1) * LK].to_vec();
            let mut k = mixed[KEY_DIM + hh * LK..KEY_DIM + (hh + 1) * LK].to_vec();
            let v = &mixed[2 * KEY_DIM + hh * LV..2 * KEY_DIM + (hh + 1) * LV];
            l2norm(&mut q);
            l2norm(&mut k);
            let qs = 1.0 / (LK as f32).sqrt();
            for e in q.iter_mut() {
                *e *= qs;
            }
            let beta = sigmoid(b[hh]);
            let g = -alog.get(hh).exp() * softplus(a[hh] + dtb.get(hh));
            let decay = g.exp();
            let sh = &mut s[hh * LK * LV..(hh + 1) * LK * LV]; // [LK][LV]
            for e in sh.iter_mut() {
                *e *= decay;
            }
            // kv_mem[v] = sum_k S[k][v] k[k]
            let mut delta = vec![0f32; LV];
            for vv in 0..LV {
                let mut acc = 0f64;
                for kk in 0..LK {
                    acc += sh[kk * LV + vv] as f64 * k[kk] as f64;
                }
                delta[vv] = (v[vv] - acc as f32) * beta;
            }
            for kk in 0..LK {
                for vv in 0..LV {
                    sh[kk * LV + vv] += k[kk] * delta[vv];
                }
            }
            for vv in 0..LV {
                let mut acc = 0f64;
                for kk in 0..LK {
                    acc += sh[kk * LV + vv] as f64 * q[kk] as f64;
                }
                out[hh * LV + vv] = acc as f32;
            }
        }
        let nw = self.t(&p("norm.weight"));
        let mut normed = vec![0f32; VAL_DIM];
        for hh in 0..LH {
            let o = rmsnorm_gated(&out[hh * LV..(hh + 1) * LV], nw, &z[hh * LV..(hh + 1) * LV]);
            normed[hh * LV..(hh + 1) * LV].copy_from_slice(&o);
        }
        matvec(self.t(&p("out_proj.weight")), &normed, D)
    }

    fn full_attn(&self, l: usize, st: &mut State, x: &[f32]) -> Vec<f32> {
        let p = |n: &str| format!("layers.{l}.self_attn.{n}");
        let qg = matvec(self.t(&p("q_proj.weight")), x, NH * HD * 2); // per head: [query HD][gate HD]
        let kk = matvec(self.t(&p("k_proj.weight")), x, NKV * HD);
        let vv = matvec(self.t(&p("v_proj.weight")), x, NKV * HD);
        let qn = self.t(&p("q_norm.weight"));
        let kn = self.t(&p("k_norm.weight"));
        let pos = st.pos as f64;
        let rope = |v: &mut [f32]| {
            // rotate_half on the first ROT dims, cos/sin = cat(freqs, freqs)
            let half = ROT / 2;
            let mut out = v[..ROT].to_vec();
            for i in 0..ROT {
                // as the reference computes it: inv_freq and the angle in float32
                let f = i % half;
                let inv = 1.0f32 / (ROPE_THETA as f32).powf((2 * f) as f32 / ROT as f32);
                let ang = pos as f32 * inv;
                let (sn, cs) = (ang.sin(), ang.cos());
                let rot = if i < half { -v[i + half] } else { v[i - half] };
                out[i] = v[i] * cs + rot * sn;
            }
            v[..ROT].copy_from_slice(&out);
        };
        let mut q = vec![0f32; NH * HD];
        let mut gate = vec![0f32; NH * HD];
        for h in 0..NH {
            let mut qh = rmsnorm1p(&qg[h * 2 * HD..h * 2 * HD + HD], qn);
            rope(&mut qh);
            q[h * HD..(h + 1) * HD].copy_from_slice(&qh);
            gate[h * HD..(h + 1) * HD].copy_from_slice(&qg[h * 2 * HD + HD..(h + 1) * 2 * HD]);
        }
        let mut knew = vec![0f32; NKV * HD];
        for h in 0..NKV {
            let mut kh = rmsnorm1p(&kk[h * HD..(h + 1) * HD], kn);
            if self.fault.as_deref() != Some("no_rope_k") {
                rope(&mut kh);
            }
            knew[h * HD..(h + 1) * HD].copy_from_slice(&kh);
        }
        st.kcache[l].extend_from_slice(&knew);
        st.vcache[l].extend_from_slice(&vv);
        let n = st.kcache[l].len() / (NKV * HD);
        let scale = 1.0 / (HD as f64).sqrt();
        let mut o = vec![0f32; NH * HD];
        for h in 0..NH {
            let kvh = h / (NH / NKV);
            let qh = &q[h * HD..(h + 1) * HD];
            let mut sc = vec![0f64; n];
            for t in 0..n {
                let kt = &st.kcache[l][(t * NKV + kvh) * HD..(t * NKV + kvh + 1) * HD];
                let mut s = 0f64;
                for i in 0..HD {
                    s += qh[i] as f64 * kt[i] as f64;
                }
                sc[t] = s * scale;
            }
            let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut z = 0f64;
            for s in sc.iter_mut() {
                *s = (*s - mx).exp();
                z += *s;
            }
            for i in 0..HD {
                let mut acc = 0f64;
                for t in 0..n {
                    acc += sc[t] / z * st.vcache[l][(t * NKV + kvh) * HD + i] as f64;
                }
                o[h * HD + i] = acc as f32 * sigmoid(gate[h * HD + i]);
            }
        }
        matvec(self.t(&p("o_proj.weight")), &o, D)
    }
}

/// A minimal .npy reader for the reference files (little-endian <i4 and <f4, C order).
pub fn read_npy(path: &str) -> (Vec<usize>, Vec<u8>, String) {
    let raw = fs::read(path).expect("read npy");
    assert_eq!(&raw[..6], b"\x93NUMPY");
    let (hl, start) = if raw[6] == 1 {
        (u16::from_le_bytes([raw[8], raw[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize, 12)
    };
    let header = String::from_utf8_lossy(&raw[start..start + hl]).to_string();
    let descr = header.split("'descr': '").nth(1).unwrap().split('\'').next().unwrap().to_string();
    let shp = header.split("'shape': (").nth(1).unwrap().split(')').next().unwrap();
    let shape: Vec<usize> = shp.split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse().unwrap()).collect();
    (shape, raw[start + hl..].to_vec(), descr)
}

pub fn npy_f32(path: &str) -> (Vec<usize>, Vec<f32>) {
    let (s, b, d) = read_npy(path);
    assert_eq!(d, "<f4");
    (s, b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

pub fn npy_i32(path: &str) -> Vec<i32> {
    let (_, b, d) = read_npy(path);
    assert_eq!(d, "<i4");
    b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
