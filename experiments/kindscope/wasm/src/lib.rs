//! GoldWorm v6 base, written from its tensor layout (as `../cal1.py`'s `Port` is), with every one of the 13 writes
//! to the state exposed, an intervention list applied in the forward pass, and a reverse pass that gives the gradient
//! of a chosen sum of log-probabilities with respect to every write and every weight. f32 throughout. No dependency.
//!
//! Sites: 0 the embedding, 1 + 2i the attention write of block i, 2 + 2i the MLP write of block i (i in 0..6).
//! The state after site s is the sum of writes 0..=s (the frame CAL-1 closes).

pub const D: usize = 192;
pub const NH: usize = 4;
pub const HD: usize = D / NH;
pub const NL: usize = 6;
pub const V: usize = 256;
pub const CTX: usize = 256;
pub const FF: usize = 768;
pub const NS: usize = 1 + 2 * NL;
pub const NT: usize = 2 + 8 * NL + 3;
pub const VEC_SLOTS: usize = 200;
const EPS: f32 = 1e-5;

/// Tensor ids, in the order the page copies them from the published file:
/// 0 wte, 1 wpe, then for block i at 2 + 8 i: ln1.weight, ln1.bias, attn.qkv, attn.proj, ln2.weight, ln2.bias,
/// mlp.fc, mlp.proj; then ln_f.weight, ln_f.bias, head.
pub fn tensor_shape(id: usize) -> (usize, usize) {
    match id {
        0 | 1 => (256, D),
        i if i >= 2 && i < 2 + 8 * NL => match (i - 2) % 8 {
            0 | 1 | 4 | 5 => (1, D),
            2 => (3 * D, D),
            3 => (D, D),
            6 => (FF, D),
            _ => (D, FF),
        },
        i if i == 2 + 8 * NL || i == 3 + 8 * NL => (1, D),
        _ => (V, D),
    }
}

pub const OP_ZERO: i32 = 0;
pub const OP_ADD: i32 = 1;
pub const OP_REPLACE: i32 = 2;
pub const OP_PROJECT_OUT: i32 = 3;
pub const OP_HEAD_ZERO: i32 = 4;
pub const OP_SCALE: i32 = 5;
/// The read about an axis d (unit): state <- e * state + (1 - e) (d . state) d. It keeps the part along d and the
/// share e of what lies across (CIRISHolon `lean/CIRISHolon/Read.lean`). OP_PROJECT_OUT is its complement at e = 0.
pub const OP_READ: i32 = 6;
/// The read about a span: state <- e * state + (1 - e) P_S state, with S the `head` orthonormal vectors that start
/// at `vec`. Rank 1 is OP_READ.
pub const OP_READ_SPAN: i32 = 7;
/// The read about a span, taken about a centre c: state <- c + e (state - c) + (1 - e) P_S (state - c). The centre is
/// the vector that follows the span's `head` vectors.
pub const OP_READ_SPAN_ABOUT: i32 = 8;
/// Removal of a span about a centre c: state <- state - P_S (state - c). The complement of the hard read about c.
pub const OP_REMOVE_SPAN_ABOUT: i32 = 9;

/// One intervention. `pos` -1 is every position. `vec` is an offset (in f32s) into the engine's vector buffer.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Op {
    pub site: i32,
    pub pos: i32,
    pub kind: i32,
    pub head: i32,
    pub alpha: f32,
    pub vec: i32,
}

pub struct Engine {
    pub w: Vec<Vec<f32>>,  // canonical, as in the file: [out][in] row-major
    pub wt: Vec<Vec<f32>>, // transposed copies of the matrices, [in][out], for the forward pass
    pub g: Vec<Vec<f32>>,  // gradients, same shapes as w
    pub t: usize,
    pub tokens: Vec<u8>,
    pub ops: Vec<Op>,
    pub vecs: Vec<f32>,
    pub writes: Vec<f32>, // NS x CTX x D
    pub states: Vec<f32>, // NS x CTX x D, the state after each site
    pub gwrites: Vec<f32>, // NS x CTX x D, d objective / d write
    pub logits: Vec<f32>, // CTX x V
    mu1: Vec<f32>, r1: Vec<f32>, n1: Vec<f32>, h1: Vec<f32>, // per layer
    qkv: Vec<f32>, att: Vec<f32>, o: Vec<f32>,
    mu2: Vec<f32>, r2: Vec<f32>, n2: Vec<f32>, h2: Vec<f32>,
    a: Vec<f32>, ge: Vec<f32>,
    muf: Vec<f32>, rf: Vec<f32>, nf: Vec<f32>, hf: Vec<f32>,
    dx: Vec<f32>, dq: Vec<f32>, dob: Vec<f32>, dz: Vec<f32>, tmp: Vec<f32>,
}

#[inline(always)]
fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    for (yy, xx) in y.iter_mut().zip(x.iter()) {
        *yy += a * *xx;
    }
}

#[inline(always)]
fn dot(x: &[f32], y: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let n = x.len() / 8 * 8;
    let (xa, xb) = x.split_at(n);
    let (ya, yb) = y.split_at(n);
    for (cx, cy) in xa.chunks_exact(8).zip(ya.chunks_exact(8)) {
        for i in 0..8 {
            acc[i] += cx[i] * cy[i];
        }
    }
    let mut s = (acc[0] + acc[4]) + (acc[1] + acc[5]) + (acc[2] + acc[6]) + (acc[3] + acc[7]);
    for (a, b) in xb.iter().zip(yb.iter()) {
        s += a * b;
    }
    s
}

/// One state intervention (project out, read, read about a span) on one position's state. Each is its own adjoint,
/// so the reverse pass applies the same map to the gradient.
#[inline]
fn state_op(op: &Op, vecs: &[f32], x: &mut [f32]) {
    let vo = op.vec.max(0) as usize;
    match op.kind {
        OP_PROJECT_OUT => {
            let c = dot(x, &vecs[vo..vo + D]);
            for i in 0..D {
                x[i] -= c * vecs[vo + i];
            }
        }
        OP_READ => {
            let c = dot(x, &vecs[vo..vo + D]);
            for i in 0..D {
                x[i] = op.alpha * x[i] + (1.0 - op.alpha) * c * vecs[vo + i];
            }
        }
        OP_READ_SPAN => {
            let n = op.head.max(0) as usize;
            let mut cs = [0f32; VEC_SLOTS];
            for k in 0..n {
                cs[k] = dot(x, &vecs[vo + k * D..vo + (k + 1) * D]);
            }
            for v in x.iter_mut() {
                *v *= op.alpha;
            }
            for k in 0..n {
                axpy(x, (1.0 - op.alpha) * cs[k], &vecs[vo + k * D..vo + (k + 1) * D]);
            }
        }
        OP_READ_SPAN_ABOUT | OP_REMOVE_SPAN_ABOUT => {
            let n = op.head.max(0) as usize;
            let c = &vecs[vo + n * D..vo + (n + 1) * D];
            let mut cs = [0f32; VEC_SLOTS];
            for k in 0..n {
                let v = &vecs[vo + k * D..vo + (k + 1) * D];
                cs[k] = dot(x, v) - dot(c, v);
            }
            if op.kind == OP_READ_SPAN_ABOUT {
                for i in 0..D {
                    x[i] = c[i] + op.alpha * (x[i] - c[i]);
                }
                for k in 0..n {
                    axpy(x, (1.0 - op.alpha) * cs[k], &vecs[vo + k * D..vo + (k + 1) * D]);
                }
            } else {
                for k in 0..n {
                    axpy(x, -cs[k], &vecs[vo + k * D..vo + (k + 1) * D]);
                }
            }
        }
        _ => {}
    }
}
/// The linear part of a state intervention, applied to a gradient (each linear part is symmetric).
#[inline]
fn state_op_adjoint(op: &Op, vecs: &[f32], g: &mut [f32]) {
    let vo = op.vec.max(0) as usize;
    let n = op.head.max(0) as usize;
    match op.kind {
        OP_READ_SPAN_ABOUT => {
            let lin = Op { kind: OP_READ_SPAN, ..*op };
            state_op(&lin, vecs, g);
        }
        OP_REMOVE_SPAN_ABOUT => {
            let mut cs = [0f32; VEC_SLOTS];
            for k in 0..n {
                cs[k] = dot(g, &vecs[vo + k * D..vo + (k + 1) * D]);
            }
            for k in 0..n {
                axpy(g, -cs[k], &vecs[vo + k * D..vo + (k + 1) * D]);
            }
        }
        _ => state_op(op, vecs, g),
    }
}
#[inline]
fn is_state_op(kind: i32) -> bool {
    kind == OP_PROJECT_OUT || kind == OP_READ || kind == OP_READ_SPAN || kind == OP_READ_SPAN_ABOUT || kind == OP_REMOVE_SPAN_ABOUT
}

/// out = n * w + b with n = (x - mean) * rstd; keeps mean-free n and rstd for the reverse pass.
fn layer_norm(x: &[f32], w: &[f32], b: &[f32], n: &mut [f32], out: &mut [f32]) -> (f32, f32) {
    let mut mu = 0f32;
    for v in x {
        mu += *v;
    }
    mu /= D as f32;
    let mut var = 0f32;
    for v in x {
        var += (*v - mu) * (*v - mu);
    }
    var /= D as f32;
    let r = 1.0 / (var + EPS).sqrt();
    for i in 0..D {
        n[i] = (x[i] - mu) * r;
        out[i] = n[i] * w[i] + b[i];
    }
    (mu, r)
}

/// d x from d out; adds the weight and bias gradients.
fn layer_norm_back(dout: &[f32], n: &[f32], r: f32, w: &[f32], gw: &mut [f32], gb: &mut [f32], dx: &mut [f32]) {
    let mut m1 = 0f32;
    let mut m2 = 0f32;
    for i in 0..D {
        gw[i] += dout[i] * n[i];
        gb[i] += dout[i];
        let dn = dout[i] * w[i];
        m1 += dn;
        m2 += dn * n[i];
    }
    m1 /= D as f32;
    m2 /= D as f32;
    for i in 0..D {
        dx[i] = r * (dout[i] * w[i] - m1 - n[i] * m2);
    }
}

const GC: f32 = 0.797_884_560_802_865_4; // sqrt(2 / pi)

#[inline(always)]
fn gelu(a: f32) -> f32 {
    0.5 * a * (1.0 + (GC * (a + 0.044715 * a * a * a)).tanh())
}

#[inline(always)]
fn gelu_d(a: f32) -> f32 {
    let th = (GC * (a + 0.044715 * a * a * a)).tanh();
    0.5 * (1.0 + th) + 0.5 * a * (1.0 - th * th) * GC * (1.0 + 3.0 * 0.044715 * a * a)
}

fn is_matrix(id: usize) -> bool {
    tensor_shape(id).0 > 1 && id > 1
}

impl Engine {
    pub fn new() -> Engine {
        let mut w = Vec::new();
        let mut wt = Vec::new();
        let mut g = Vec::new();
        for id in 0..NT {
            let (r, c) = tensor_shape(id);
            w.push(vec![0f32; r * c]);
            g.push(vec![0f32; r * c]);
            wt.push(if is_matrix(id) { vec![0f32; r * c] } else { Vec::new() });
        }
        let z = |n: usize| vec![0f32; n];
        Engine {
            w, wt, g, t: 0, tokens: vec![0u8; CTX], ops: Vec::new(), vecs: z(VEC_SLOTS * D),
            writes: z(NS * CTX * D), states: z(NS * CTX * D), gwrites: z(NS * CTX * D), logits: z(CTX * V),
            mu1: z(NL * CTX), r1: z(NL * CTX), n1: z(NL * CTX * D), h1: z(NL * CTX * D),
            qkv: z(NL * CTX * 3 * D), att: z(NL * NH * CTX * CTX), o: z(NL * CTX * D),
            mu2: z(NL * CTX), r2: z(NL * CTX), n2: z(NL * CTX * D), h2: z(NL * CTX * D),
            a: z(NL * CTX * FF), ge: z(NL * CTX * FF),
            muf: z(CTX), rf: z(CTX), nf: z(CTX * D), hf: z(CTX * D),
            dx: z(CTX * D), dq: z(CTX * 3 * D), dob: z(CTX * D), dz: z(CTX), tmp: z(FF.max(3 * D)),
        }
    }

    /// Rebuild the transposed copy of one matrix after its canonical form was written.
    pub fn sync(&mut self, id: usize) {
        if !is_matrix(id) {
            return;
        }
        let (r, c) = tensor_shape(id);
        let (w, wt) = (&self.w[id], &mut self.wt[id]);
        for i in 0..r {
            for j in 0..c {
                wt[j * r + i] = w[i * c + j];
            }
        }
    }

    pub fn sync_all(&mut self) {
        for id in 0..NT {
            self.sync(id);
        }
    }

    /// y = W x for a matrix id, through the transposed copy (one axpy per input).
    #[inline(always)]
    fn matvec(wt: &[f32], rows: usize, x: &[f32], y: &mut [f32]) {
        for v in y.iter_mut() {
            *v = 0.0;
        }
        for (j, xv) in x.iter().enumerate() {
            axpy(y, *xv, &wt[j * rows..(j + 1) * rows]);
        }
    }

    fn apply_write_ops(&mut self, site: usize) {
        let t_n = self.t;
        let base = site * CTX * D;
        for k in 0..self.ops.len() {
            let op = self.ops[k];
            if op.site as usize != site {
                continue;
            }
            let (p0, p1) = if op.pos < 0 { (0, t_n) } else { (op.pos as usize, (op.pos as usize + 1).min(t_n)) };
            for p in p0..p1 {
                let wr = &mut self.writes[base + p * D..base + (p + 1) * D];
                let vo = op.vec.max(0) as usize;
                match op.kind {
                    OP_ZERO => wr.iter_mut().for_each(|v| *v = 0.0),
                    OP_ADD => axpy(wr, op.alpha, &self.vecs[vo..vo + D]),
                    OP_REPLACE => wr.copy_from_slice(&self.vecs[vo..vo + D]),
                    OP_SCALE => wr.iter_mut().for_each(|v| *v *= op.alpha),
                    _ => {}
                }
            }
        }
    }

    /// state[site] = state[site - 1] + write[site], then any projection of this site (which changes the write too,
    /// so the writes still sum to the state).
    fn close_site(&mut self, site: usize) {
        let t_n = self.t;
        let base = site * CTX * D;
        for p in 0..t_n {
            for i in 0..D {
                let prev = if site == 0 { 0.0 } else { self.states[base - CTX * D + p * D + i] };
                self.states[base + p * D + i] = prev + self.writes[base + p * D + i];
            }
        }
        for k in 0..self.ops.len() {
            let op = self.ops[k];
            if op.site as usize != site || !is_state_op(op.kind) {
                continue;
            }
            let (p0, p1) = if op.pos < 0 { (0, t_n) } else { (op.pos as usize, (op.pos as usize + 1).min(t_n)) };
            for p in p0..p1 {
                let mut x = [0f32; D];
                x.copy_from_slice(&self.states[base + p * D..base + (p + 1) * D]);
                state_op(&op, &self.vecs, &mut x);
                for i in 0..D {
                    // the write changes by what the state changed, so the writes still sum to the state
                    self.writes[base + p * D + i] += x[i] - self.states[base + p * D + i];
                    self.states[base + p * D + i] = x[i];
                }
            }
        }
    }

    pub fn forward(&mut self) {
        let t_n = self.t;
        for p in 0..t_n {
            let tok = self.tokens[p] as usize;
            for i in 0..D {
                self.writes[p * D + i] = self.w[0][tok * D + i] + self.w[1][p * D + i];
            }
        }
        self.apply_write_ops(0);
        self.close_site(0);
        let scale = 1.0 / (HD as f32).sqrt();
        for l in 0..NL {
            let b = 2 + 8 * l;
            let sa = 1 + 2 * l;
            let sm = 2 + 2 * l;
            // attention
            for p in 0..t_n {
                let x = &self.states[(sa - 1) * CTX * D + p * D..(sa - 1) * CTX * D + (p + 1) * D];
                let o = (l * CTX + p) * D;
                let (mu, r) = layer_norm(x, &self.w[b], &self.w[b + 1], &mut self.n1[o..o + D], &mut self.h1[o..o + D]);
                self.mu1[l * CTX + p] = mu;
                self.r1[l * CTX + p] = r;
                let q = (l * CTX + p) * 3 * D;
                Self::matvec(&self.wt[b + 2], 3 * D, &self.h1[o..o + D], &mut self.qkv[q..q + 3 * D]);
            }
            for h in 0..NH {
                for p in 0..t_n {
                    let qo = (l * CTX + p) * 3 * D + h * HD;
                    let ab = ((l * NH + h) * CTX + p) * CTX;
                    let mut mx = f32::NEG_INFINITY;
                    for s in 0..=p {
                        let ko = (l * CTX + s) * 3 * D + D + h * HD;
                        let z = dot(&self.qkv[qo..qo + HD], &self.qkv[ko..ko + HD]) * scale;
                        self.att[ab + s] = z;
                        if z > mx {
                            mx = z;
                        }
                    }
                    let mut sum = 0f32;
                    for s in 0..=p {
                        let e = (self.att[ab + s] - mx).exp();
                        self.att[ab + s] = e;
                        sum += e;
                    }
                    let oo = (l * CTX + p) * D + h * HD;
                    for i in 0..HD {
                        self.o[oo + i] = 0.0;
                    }
                    for s in 0..=p {
                        let a = self.att[ab + s] / sum;
                        self.att[ab + s] = a;
                        let vo = (l * CTX + s) * 3 * D + 2 * D + h * HD;
                        let (ob, qb) = (&mut self.o, &self.qkv);
                        axpy(&mut ob[oo..oo + HD], a, &qb[vo..vo + HD]);
                    }
                }
            }
            for k in 0..self.ops.len() {
                let op = self.ops[k];
                if op.site as usize == sa && op.kind == OP_HEAD_ZERO {
                    let (p0, p1) = if op.pos < 0 { (0, t_n) } else { (op.pos as usize, (op.pos as usize + 1).min(t_n)) };
                    for p in p0..p1 {
                        let oo = (l * CTX + p) * D + (op.head as usize) * HD;
                        self.o[oo..oo + HD].iter_mut().for_each(|v| *v = 0.0);
                    }
                }
            }
            for p in 0..t_n {
                let oo = (l * CTX + p) * D;
                let wo = sa * CTX * D + p * D;
                Self::matvec(&self.wt[b + 3], D, &self.o[oo..oo + D], &mut self.writes[wo..wo + D]);
            }
            self.apply_write_ops(sa);
            self.close_site(sa);
            // MLP
            for p in 0..t_n {
                let x = &self.states[sa * CTX * D + p * D..sa * CTX * D + (p + 1) * D];
                let o = (l * CTX + p) * D;
                let (mu, r) = layer_norm(x, &self.w[b + 4], &self.w[b + 5], &mut self.n2[o..o + D], &mut self.h2[o..o + D]);
                self.mu2[l * CTX + p] = mu;
                self.r2[l * CTX + p] = r;
                let ao = (l * CTX + p) * FF;
                Self::matvec(&self.wt[b + 6], FF, &self.h2[o..o + D], &mut self.a[ao..ao + FF]);
                for i in 0..FF {
                    self.ge[ao + i] = gelu(self.a[ao + i]);
                }
                let wo = sm * CTX * D + p * D;
                Self::matvec(&self.wt[b + 7], D, &self.ge[ao..ao + FF], &mut self.writes[wo..wo + D]);
            }
            self.apply_write_ops(sm);
            self.close_site(sm);
        }
        let bf = 2 + 8 * NL;
        for p in 0..t_n {
            let x = &self.states[(NS - 1) * CTX * D + p * D..(NS - 1) * CTX * D + (p + 1) * D];
            let (mu, r) = layer_norm(x, &self.w[bf], &self.w[bf + 1], &mut self.nf[p * D..(p + 1) * D], &mut self.hf[p * D..(p + 1) * D]);
            self.muf[p] = mu;
            self.rf[p] = r;
            Self::matvec(&self.wt[bf + 2], V, &self.hf[p * D..(p + 1) * D], &mut self.logits[p * V..(p + 1) * V]);
        }
    }

    /// Recompute the LAST position only, from the state after site `from` of the last full forward pass (which must
    /// have run with no intervention), under the current interventions at sites >= `from` (those whose `pos` is -1 or
    /// the last position), and return logit[xb] - logit[yb] there. An intervention at the last position cannot change
    /// any earlier position (the model is causal), so this equals a full pass with the same interventions at the last
    /// position. Nothing kept from the full pass is changed.
    pub fn replay_last(&mut self, from: usize, xb: usize, yb: usize) -> f32 {
        let t_n = self.t;
        let p = t_n - 1;
        let scale = 1.0 / (HD as f32).sqrt();
        let mut x = [0f32; D];
        let mut w = [0f32; D];
        let mut n = [0f32; D];
        let mut h = [0f32; D];
        let mut qkv = [0f32; 3 * D];
        let mut o = [0f32; D];
        let mut a = [0f32; FF];
        let mut att = [0f32; CTX];
        // the state before site `from`, and that site's own write, as the full pass left them
        for i in 0..D {
            w[i] = self.writes[from * CTX * D + p * D + i];
            x[i] = self.states[from * CTX * D + p * D + i] - w[i];
        }
        for site in from..NS {
            if site > from {
                let l = (site - 1) / 2;
                let b = 2 + 8 * l;
                if site % 2 == 1 {
                    layer_norm(&x, &self.w[b], &self.w[b + 1], &mut n, &mut h);
                    Self::matvec(&self.wt[b + 2], 3 * D, &h, &mut qkv);
                    for hd in 0..NH {
                        let q = &qkv[hd * HD..(hd + 1) * HD];
                        let mut mx = f32::NEG_INFINITY;
                        for s in 0..=p {
                            let z = if s == p {
                                dot(q, &qkv[D + hd * HD..D + (hd + 1) * HD])
                            } else {
                                let ko = (l * CTX + s) * 3 * D + D + hd * HD;
                                dot(q, &self.qkv[ko..ko + HD])
                            } * scale;
                            att[s] = z;
                            if z > mx {
                                mx = z;
                            }
                        }
                        let mut sum = 0f32;
                        for s in 0..=p {
                            att[s] = (att[s] - mx).exp();
                            sum += att[s];
                        }
                        o[hd * HD..(hd + 1) * HD].iter_mut().for_each(|v| *v = 0.0);
                        for s in 0..=p {
                            let wgt = att[s] / sum;
                            if s == p {
                                let (ob, vb) = (&mut o[hd * HD..(hd + 1) * HD], &qkv[2 * D + hd * HD..2 * D + (hd + 1) * HD]);
                                axpy(ob, wgt, vb);
                            } else {
                                let vo = (l * CTX + s) * 3 * D + 2 * D + hd * HD;
                                axpy(&mut o[hd * HD..(hd + 1) * HD], wgt, &self.qkv[vo..vo + HD]);
                            }
                        }
                    }
                    for k in 0..self.ops.len() {
                        let op = self.ops[k];
                        if op.site as usize == site && op.kind == OP_HEAD_ZERO && (op.pos < 0 || op.pos as usize == p) {
                            let hd = op.head as usize;
                            o[hd * HD..(hd + 1) * HD].iter_mut().for_each(|v| *v = 0.0);
                        }
                    }
                    Self::matvec(&self.wt[b + 3], D, &o, &mut w);
                } else {
                    layer_norm(&x, &self.w[b + 4], &self.w[b + 5], &mut n, &mut h);
                    Self::matvec(&self.wt[b + 6], FF, &h, &mut a);
                    for v in a.iter_mut() {
                        *v = gelu(*v);
                    }
                    Self::matvec(&self.wt[b + 7], D, &a, &mut w);
                }
            }
            for k in 0..self.ops.len() {
                let op = self.ops[k];
                if op.site as usize != site || !(op.pos < 0 || op.pos as usize == p) {
                    continue;
                }
                let vo = op.vec.max(0) as usize;
                match op.kind {
                    OP_ZERO => w.iter_mut().for_each(|v| *v = 0.0),
                    OP_ADD => axpy(&mut w, op.alpha, &self.vecs[vo..vo + D]),
                    OP_REPLACE => w.copy_from_slice(&self.vecs[vo..vo + D]),
                    OP_SCALE => w.iter_mut().for_each(|v| *v *= op.alpha),
                    _ => {}
                }
            }
            for i in 0..D {
                x[i] += w[i];
            }
            for k in 0..self.ops.len() {
                let op = self.ops[k];
                if op.site as usize == site && is_state_op(op.kind) && (op.pos < 0 || op.pos as usize == p) {
                    state_op(&op, &self.vecs, &mut x);
                }
            }
        }
        let bf = 2 + 8 * NL;
        layer_norm(&x, &self.w[bf], &self.w[bf + 1], &mut n, &mut h);
        dot(&h, &self.w[bf + 2][xb * D..(xb + 1) * D]) - dot(&h, &self.w[bf + 2][yb * D..(yb + 1) * D])
    }

    /// log p(byte | position) from the last forward pass.
    pub fn logp(&self, pos: usize, byte: usize) -> f32 {
        let l = &self.logits[pos * V..(pos + 1) * V];
        let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let s: f32 = l.iter().map(|v| (*v - mx).exp()).sum();
        l[byte] - mx - s.ln()
    }

    fn back_site_ops(&mut self, site: usize) {
        // the reverse of close_site's projections: d state loses its part along the direction
        let t_n = self.t;
        for k in (0..self.ops.len()).rev() {
            let op = self.ops[k];
            if op.site as usize != site || !is_state_op(op.kind) {
                continue;
            }
            let (p0, p1) = if op.pos < 0 { (0, t_n) } else { (op.pos as usize, (op.pos as usize + 1).min(t_n)) };
            for p in p0..p1 {
                state_op_adjoint(&op, &self.vecs, &mut self.dx[p * D..(p + 1) * D]);
            }
        }
    }

    /// d objective / d (what the sublayer computed), from d objective / d write, through this site's write ops.
    fn back_write_ops(&mut self, site: usize) {
        let t_n = self.t;
        for k in (0..self.ops.len()).rev() {
            let op = self.ops[k];
            if op.site as usize != site {
                continue;
            }
            let (p0, p1) = if op.pos < 0 { (0, t_n) } else { (op.pos as usize, (op.pos as usize + 1).min(t_n)) };
            for p in p0..p1 {
                let d = &mut self.dob[p * D..(p + 1) * D];
                match op.kind {
                    OP_ZERO | OP_REPLACE => d.iter_mut().for_each(|v| *v = 0.0),
                    OP_SCALE => d.iter_mut().for_each(|v| *v *= op.alpha),
                    _ => {}
                }
            }
        }
    }

    /// Reverse pass for the objective sum_k coef_k * log p(byte_k | pos_k), on the last forward pass.
    /// Fills `gwrites` (d objective / d the state after each site, which is d objective / d a push added there, after
    /// that site's own interventions) and `g` (d objective / d each weight; zeroed first).
    pub fn backward(&mut self, targets: &[(usize, usize, f32)]) {
        let t_n = self.t;
        for g in self.g.iter_mut() {
            g.iter_mut().for_each(|v| *v = 0.0);
        }
        self.dx[..t_n * D].iter_mut().for_each(|v| *v = 0.0);
        let bf = 2 + 8 * NL;
        let mut dl = vec![0f32; V];
        let mut dh = vec![0f32; D];
        let mut dxp = vec![0f32; D];
        // head and final norm; several targets may share a position
        let mut seen = vec![false; t_n];
        for &(pos, _, _) in targets {
            if seen[pos] {
                continue;
            }
            seen[pos] = true;
            let l = &self.logits[pos * V..(pos + 1) * V];
            let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let s: f32 = l.iter().map(|v| (*v - mx).exp()).sum();
            dl.iter_mut().for_each(|v| *v = 0.0);
            for &(p2, byte, coef) in targets {
                if p2 != pos {
                    continue;
                }
                for v in 0..V {
                    dl[v] -= coef * (l[v] - mx).exp() / s;
                }
                dl[byte] += coef;
            }
            dh.iter_mut().for_each(|v| *v = 0.0);
            for v in 0..V {
                if dl[v] != 0.0 {
                    axpy(&mut dh, dl[v], &self.w[bf + 2][v * D..(v + 1) * D]);
                    axpy(&mut self.g[bf + 2][v * D..(v + 1) * D], dl[v], &self.hf[pos * D..(pos + 1) * D]);
                }
            }
            let (gw, gb) = {
                let (a, b) = self.g.split_at_mut(bf + 1);
                (&mut a[bf], &mut b[0])
            };
            layer_norm_back(&dh, &self.nf[pos * D..(pos + 1) * D], self.rf[pos], &self.w[bf], gw, gb, &mut dxp);
            self.dx[pos * D..(pos + 1) * D].copy_from_slice(&dxp);
        }
        let scale = 1.0 / (HD as f32).sqrt();
        for l in (0..NL).rev() {
            let b = 2 + 8 * l;
            let sa = 1 + 2 * l;
            let sm = 2 + 2 * l;
            // MLP site
            self.gwrites[sm * CTX * D..sm * CTX * D + t_n * D].copy_from_slice(&self.dx[..t_n * D]);
            self.back_site_ops(sm);
            self.dob[..t_n * D].copy_from_slice(&self.dx[..t_n * D]);
            self.back_write_ops(sm);
            for p in 0..t_n {
                let dm = &self.dob[p * D..(p + 1) * D];
                if dm.iter().all(|v| *v == 0.0) {
                    continue;
                }
                let ao = (l * CTX + p) * FF;
                let da = &mut self.tmp[..FF];
                da.iter_mut().for_each(|v| *v = 0.0);
                for oi in 0..D {
                    if dm[oi] != 0.0 {
                        axpy(da, dm[oi], &self.w[b + 7][oi * FF..(oi + 1) * FF]);
                        axpy(&mut self.g[b + 7][oi * FF..(oi + 1) * FF], dm[oi], &self.ge[ao..ao + FF]);
                    }
                }
                dh.iter_mut().for_each(|v| *v = 0.0);
                let ho = (l * CTX + p) * D;
                for f in 0..FF {
                    let d = da[f] * gelu_d(self.a[ao + f]);
                    if d != 0.0 {
                        axpy(&mut dh, d, &self.w[b + 6][f * D..(f + 1) * D]);
                        axpy(&mut self.g[b + 6][f * D..(f + 1) * D], d, &self.h2[ho..ho + D]);
                    }
                }
                let (gw, gb) = {
                    let (x, y) = self.g.split_at_mut(b + 5);
                    (&mut x[b + 4], &mut y[0])
                };
                layer_norm_back(&dh, &self.n2[ho..ho + D], self.r2[l * CTX + p], &self.w[b + 4], gw, gb, &mut dxp);
                axpy(&mut self.dx[p * D..(p + 1) * D], 1.0, &dxp);
            }
            // attention site
            self.gwrites[sa * CTX * D..sa * CTX * D + t_n * D].copy_from_slice(&self.dx[..t_n * D]);
            self.back_site_ops(sa);
            self.dob[..t_n * D].copy_from_slice(&self.dx[..t_n * D]);
            self.back_write_ops(sa);
            self.dq[..t_n * 3 * D].iter_mut().for_each(|v| *v = 0.0);
            // d o = Wproj^T d y; d Wproj += d y (x) o
            let mut dos = vec![0f32; D];
            for p in 0..t_n {
                let dy_nonzero = self.dob[p * D..(p + 1) * D].iter().any(|v| *v != 0.0);
                if !dy_nonzero {
                    continue;
                }
                let oo = (l * CTX + p) * D;
                dos.iter_mut().for_each(|v| *v = 0.0);
                for oi in 0..D {
                    let d = self.dob[p * D + oi];
                    if d != 0.0 {
                        axpy(&mut dos, d, &self.w[b + 3][oi * D..(oi + 1) * D]);
                        axpy(&mut self.g[b + 3][oi * D..(oi + 1) * D], d, &self.o[oo..oo + D]);
                    }
                }
                for k in 0..self.ops.len() {
                    let op = self.ops[k];
                    if op.site as usize == sa && op.kind == OP_HEAD_ZERO && (op.pos < 0 || op.pos as usize == p) {
                        let h = op.head as usize;
                        dos[h * HD..(h + 1) * HD].iter_mut().for_each(|v| *v = 0.0);
                    }
                }
                for h in 0..NH {
                    let ab = ((l * NH + h) * CTX + p) * CTX;
                    let doh = &dos[h * HD..(h + 1) * HD];
                    if doh.iter().all(|v| *v == 0.0) {
                        continue;
                    }
                    // d A[s] = d o . v[s]; softmax; then to q, k, v
                    let mut bar = 0f32;
                    for s in 0..=p {
                        let vo = (l * CTX + s) * 3 * D + 2 * D + h * HD;
                        let da = dot(doh, &self.qkv[vo..vo + HD]);
                        self.dz[s] = da;
                        bar += self.att[ab + s] * da;
                    }
                    let qo = (l * CTX + p) * 3 * D + h * HD;
                    for s in 0..=p {
                        let a = self.att[ab + s];
                        let dzv = a * (self.dz[s] - bar) * scale;
                        let ko = (l * CTX + s) * 3 * D + D + h * HD;
                        let vo = (l * CTX + s) * 3 * D + 2 * D + h * HD;
                        // dv[s] += a * d o ; dk[s] += dz * q[p] ; dq[p] += dz * k[s]
                        // dq holds one layer: its offsets are those of qkv without the layer's base
                        let lb = l * CTX * 3 * D;
                        for i in 0..HD {
                            self.dq[vo - lb + i] += a * doh[i];
                            self.dq[ko - lb + i] += dzv * self.qkv[qo + i];
                            self.dq[qo - lb + i] += dzv * self.qkv[ko + i];
                        }
                    }
                }
            }
            for p in 0..t_n {
                let q = p * 3 * D;
                let ho = (l * CTX + p) * D;
                dh.iter_mut().for_each(|v| *v = 0.0);
                let mut any = false;
                for r in 0..3 * D {
                    let d = self.dq[q + r];
                    if d != 0.0 {
                        any = true;
                        axpy(&mut dh, d, &self.w[b + 2][r * D..(r + 1) * D]);
                        axpy(&mut self.g[b + 2][r * D..(r + 1) * D], d, &self.h1[ho..ho + D]);
                    }
                }
                if !any {
                    continue;
                }
                let (gw, gb) = {
                    let (x, y) = self.g.split_at_mut(b + 1);
                    (&mut x[b], &mut y[0])
                };
                layer_norm_back(&dh, &self.n1[ho..ho + D], self.r1[l * CTX + p], &self.w[b], gw, gb, &mut dxp);
                axpy(&mut self.dx[p * D..(p + 1) * D], 1.0, &dxp);
            }
        }
        self.gwrites[..t_n * D].copy_from_slice(&self.dx[..t_n * D]);
        self.back_site_ops(0);
        self.dob[..t_n * D].copy_from_slice(&self.dx[..t_n * D]);
        self.back_write_ops(0);
        for p in 0..t_n {
            let tok = self.tokens[p] as usize;
            for i in 0..D {
                let d = self.dob[p * D + i];
                self.g[0][tok * D + i] += d;
                self.g[1][p * D + i] += d;
            }
        }
    }
}

impl Default for Engine {
    fn default() -> Self {
        Engine::new()
    }
}

// ---- the wasm boundary: plain extern "C", one engine ----

static mut ENGINE: *mut Engine = core::ptr::null_mut();
static mut TARGETS: Vec<(usize, usize, f32)> = Vec::new();

#[allow(static_mut_refs)]
unsafe fn eng() -> &'static mut Engine {
    if ENGINE.is_null() {
        ENGINE = Box::into_raw(Box::new(Engine::new()));
    }
    &mut *ENGINE
}

#[no_mangle]
pub unsafe extern "C" fn ks_init() -> i32 {
    eng();
    NT as i32
}
#[no_mangle]
pub unsafe extern "C" fn ks_weight_ptr(id: i32) -> *mut f32 {
    eng().w[id as usize].as_mut_ptr()
}
#[no_mangle]
pub unsafe extern "C" fn ks_weight_len(id: i32) -> i32 {
    eng().w[id as usize].len() as i32
}
#[no_mangle]
pub unsafe extern "C" fn ks_grad_ptr(id: i32) -> *mut f32 {
    eng().g[id as usize].as_mut_ptr()
}
#[no_mangle]
pub unsafe extern "C" fn ks_sync(id: i32) {
    if id < 0 {
        eng().sync_all()
    } else {
        eng().sync(id as usize)
    }
}
#[no_mangle]
pub unsafe extern "C" fn ks_tokens_ptr() -> *mut u8 {
    eng().tokens.as_mut_ptr()
}
#[no_mangle]
pub unsafe extern "C" fn ks_vecs_ptr() -> *mut f32 {
    eng().vecs.as_mut_ptr()
}
#[no_mangle]
pub unsafe extern "C" fn ks_vecs_len() -> i32 {
    eng().vecs.len() as i32
}
#[no_mangle]
pub unsafe extern "C" fn ks_ops_clear() {
    eng().ops.clear()
}
#[no_mangle]
pub unsafe extern "C" fn ks_op(site: i32, pos: i32, kind: i32, head: i32, alpha: f32, vec: i32) {
    eng().ops.push(Op { site, pos, kind, head, alpha, vec })
}
#[no_mangle]
pub unsafe extern "C" fn ks_forward(t: i32) {
    let e = eng();
    e.t = (t.max(1) as usize).min(CTX);
    e.forward()
}
#[no_mangle]
pub unsafe extern "C" fn ks_logits_ptr() -> *const f32 {
    eng().logits.as_ptr()
}
#[no_mangle]
pub unsafe extern "C" fn ks_writes_ptr() -> *const f32 {
    eng().writes.as_ptr()
}
#[no_mangle]
pub unsafe extern "C" fn ks_states_ptr() -> *const f32 {
    eng().states.as_ptr()
}
#[no_mangle]
pub unsafe extern "C" fn ks_gwrites_ptr() -> *const f32 {
    eng().gwrites.as_ptr()
}
#[no_mangle]
pub unsafe extern "C" fn ks_att_ptr() -> *const f32 {
    eng().att.as_ptr()
}
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn ks_targets_clear() {
    TARGETS.clear()
}
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn ks_target(pos: i32, byte: i32, coef: f32) {
    TARGETS.push((pos as usize, byte as usize, coef))
}
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn ks_backward() {
    let t = TARGETS.clone();
    eng().backward(&t)
}
/// logit[xb] - logit[yb] at the last position, recomputed from site `from` under the current interventions there.
#[no_mangle]
pub unsafe extern "C" fn ks_replay_last(from: i32, xb: i32, yb: i32) -> f32 {
    eng().replay_last(from as usize, xb as usize, yb as usize)
}
/// Run `n` replays in one call. Each job is 7 numbers in `jobs`: site, kind, rank, dose, the offset in the engine's
/// vectors where its vectors start, from, and one spare. For every job the interventions are cleared, the one
/// intervention is set at the last position, and the answer is written to `out`.
#[no_mangle]
pub unsafe extern "C" fn ks_replay_batch(jobs: *const f32, n: i32, xb: i32, yb: i32, out: *mut f32) {
    let e = eng();
    let p = e.t as i32 - 1;
    for j in 0..n as usize {
        let q = core::slice::from_raw_parts(jobs.add(j * 7), 7);
        e.ops.clear();
        e.ops.push(Op { site: q[0] as i32, pos: p, kind: q[1] as i32, head: q[2] as i32, alpha: q[3], vec: q[4] as i32 });
        *out.add(j) = e.replay_last(q[5] as usize, xb as usize, yb as usize);
    }
    e.ops.clear();
}
#[no_mangle]
pub unsafe extern "C" fn ks_logp(pos: i32, byte: i32) -> f32 {
    eng().logp(pos as usize, byte as usize)
}
