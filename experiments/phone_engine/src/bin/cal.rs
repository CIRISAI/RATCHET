//! CAL-Q1: run the referee lane on the reference's own token ids and compare with the reference.
//! Usage: cal <weights.safetensors> <reference_dir> <out.json> [--fault NAME] [--only ID]
use phone_engine::*;
use std::env;

fn main() {
    let a: Vec<String> = env::args().collect();
    let (wpath, rdir, out) = (&a[1], &a[2], &a[3]);
    let flag = |n: &str| a.iter().position(|x| x == n).map(|i| a[i + 1].clone());
    let mut m = Model::load(wpath);
    m.fault = flag("--fault");
    let index: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{rdir}/index.json")).unwrap()).unwrap();
    let mut res = serde_json::Map::new();
    for (name, _) in index.as_object().unwrap() {
        if name.starts_with('_') || flag("--only").map_or(false, |o| &o != name) {
            continue;
        }
        let ids = npy_i32(&format!("{rdir}/{name}.ids.npy"));
        let (_, refl) = npy_f32(&format!("{rdir}/{name}.logits.npy"));
        let (_, refh) = npy_f32(&format!("{rdir}/{name}.hidden_last.npy"));
        let (_, refd) = npy_f32(&format!("{rdir}/{name}.decode_last.npy"));
        let mut st = m.new_state();
        let (mut maxabs, mut top1_agree, mut kl_max) = (0f64, 0usize, 0f64);
        let mut last_hidden = vec![];
        let mut last_logits = vec![];
        let n = ids.len();
        for (t, &tok) in ids.iter().enumerate() {
            let keep = t == n - 1;
            let (lg, kept) = m.step(&mut st, tok as u32, keep);
            let r = &refl[t * V..(t + 1) * V];
            let mut am = (0usize, f32::NEG_INFINITY);
            let mut rm = (0usize, f32::NEG_INFINITY);
            for i in 0..V {
                maxabs = maxabs.max((lg[i] - r[i]).abs() as f64);
                if lg[i] > am.1 { am = (i, lg[i]); }
                if r[i] > rm.1 { rm = (i, r[i]); }
            }
            if am.0 == rm.0 { top1_agree += 1; }
            // KL(reference || engine)
            let lse = |x: &[f32]| { let mx = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64; mx + x.iter().map(|v| ((*v as f64) - mx).exp()).sum::<f64>().ln() };
            let (lr, le) = (lse(r), lse(&lg));
            let mut kl = 0f64;
            for i in 0..V { let pr = (r[i] as f64 - lr).exp(); kl += pr * ((r[i] as f64 - lr) - (lg[i] as f64 - le)); }
            kl_max = kl_max.max(kl);
            if keep { last_hidden = kept; last_logits = lg; }
        }
        // the state after every layer at the last position, relative error
        let mut hid = vec![];
        for (j, h) in last_hidden.iter().enumerate() {
            let r = &refh[j * D..(j + 1) * D];
            let num: f64 = h.iter().zip(r).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt();
            let den: f64 = r.iter().map(|b| (*b as f64).powi(2)).sum::<f64>().sqrt();
            hid.push(num / den.max(1e-30));
        }
        let dec_maxabs = last_logits.iter().zip(&refd).map(|(a, b)| (a - b).abs() as f64).fold(0f64, f64::max);
        eprintln!("{name}: n {n} top1 {top1_agree}/{n} maxabs {maxabs:.3e} kl_max {kl_max:.3e} hidden_rel_max {:.3e} decode_maxabs {dec_maxabs:.3e}", hid.iter().cloned().fold(0f64, f64::max));
        res.insert(name.clone(), serde_json::json!({"n": n, "top1_agree": top1_agree, "logit_maxabs": maxabs, "kl_max": kl_max,
            "hidden_rel": hid, "decode_last_maxabs": dec_maxabs}));
    }
    res.insert("_fault".into(), serde_json::json!(m.fault));
    std::fs::write(out, serde_json::to_string_pretty(&serde_json::Value::Object(res)).unwrap()).unwrap();
}
