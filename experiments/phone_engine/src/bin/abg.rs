//! ABG-1: GoldWorm dense against GoldWorm with each block's MLP computed by the GEN-1 objects or PATH-1's router,
//! decoded byte by byte with the same kernel. Quality (bits per byte, teacher-forced), matrix entries read per byte,
//! and time per byte with warm caches and with caches evicted before every byte.
//! Usage: abg <goldworm.safetensors> <objects.safetensors> <text> <out.json> [--seqs N] [--cold N] [--ref ref.safetensors]
use phone_engine::gw::*;
use phone_engine::read_safetensors;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let flag = |n: &str| a.iter().position(|x| x == n).map(|i| a[i + 1].clone());
    let gw = Gw::load(&a[1]);
    let ot = read_safetensors(&a[2], &[""]);
    let text = std::fs::read(&a[3]).unwrap();
    let nseq: usize = flag("--seqs").map_or(200, |s| s.parse().unwrap());
    let ncold: usize = flag("--cold").map_or(20, |s| s.parse().unwrap());
    let mut arms: Vec<(String, Arm)> = vec![("dense".into(), Arm::Dense)];
    for q in [16, 32, 64] {
        arms.push((format!("live_{q}"), Arm::Obj(load_obj(&ot, &format!("live_{q}"), true))));
        arms.push((format!("static_{q}"), Arm::Obj(load_obj(&ot, &format!("static_{q}"), false))));
        if ot.contains_key(&format!("traced_{q}.0.ut")) {
            arms.push((format!("traced_{q}"), Arm::Obj(load_obj(&ot, &format!("traced_{q}"), true))));
        }
    }
    arms.push(("plant".into(), Arm::Obj(load_obj(&ot, "plant", true))));
    for (name, mean_fill) in [("skip_0.6", false), ("skipmean_0.6", true)] {
        arms.push((name.into(), Arm::Skip { blocks: load_skip(&ot), frac: 0.6, mean_fill }));
    }
    let mut res = serde_json::Map::new();
    // G2: every arm against its NumPy reference at the last position of fixed windows
    if let Some(r) = flag("--ref") {
        let rt = read_safetensors(&r, &[""]);
        let ids = rt["ref.ids"].to_f32();
        let nw = ids.len() / 128;
        let mut gate = serde_json::Map::new();
        for (name, arm) in &arms {
            let want = rt[&format!("ref.{name}")].to_f32();
            let mut worst = 0f32;
            for w in 0..nw {
                let mut st = gw.state();
                let mut rd = 0u64;
                let mut lg = vec![];
                for t in 0..128 {
                    lg = gw.step(arm, &mut st, ids[w * 128 + t] as u8, &mut rd);
                }
                for i in 0..VOC {
                    worst = worst.max((lg[i] - want[w * VOC + i]).abs());
                }
            }
            gate.insert(name.clone(), serde_json::json!(worst));
        }
        eprintln!("gate {:?}", gate);
        res.insert("_gate_vs_numpy_maxabs".into(), serde_json::Value::Object(gate));
    }
    // sequences of CTX bytes at seeded offsets
    let mut s: u64 = 20261212;
    let mut next = || { s = s.wrapping_add(0x9E3779B97F4A7C15); let mut z = s; z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB); z ^ (z >> 31) };
    let offs: Vec<usize> = (0..nseq).map(|_| (next() % (text.len() - CTX - 1) as u64) as usize).collect();
    let mut evict = vec![0u8; 96 << 20];
    let mut sink = 0u64;
    let na = arms.len();
    let (mut bits, mut warm, mut cold, mut reads) = (vec![0f64; na], vec![vec![]; na], vec![vec![]; na], vec![0u64; na]);
    let mut nbytes = 0u64;
    for (si, &o) in offs.iter().enumerate() {
        let seq = &text[o..o + CTX];
        nbytes += (CTX - 1) as u64;
        // arms interleaved per sequence, order rotated, so drift spreads over all of them
        for k in 0..na {
            let ai = (k + si) % na;
            let arm = &arms[ai].1;
            let is_cold = si < ncold;
            let mut st = gw.state();
            let mut ns = 0u128;
            for t in 0..CTX - 1 {
                if is_cold {
                    for j in (0..evict.len()).step_by(64) { evict[j] = evict[j].wrapping_add(1); }
                    sink += evict[(t * 4099) % evict.len()] as u64;
                }
                let t0 = Instant::now();
                let lg = gw.step(arm, &mut st, seq[t], &mut reads[ai]);
                ns += t0.elapsed().as_nanos();
                let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                let lse = mx + lg.iter().map(|v| (*v as f64 - mx).exp()).sum::<f64>().ln();
                bits[ai] += (lse - lg[seq[t + 1] as usize] as f64) / std::f64::consts::LN_2;
            }
            let per = ns as f64 / (CTX - 1) as f64;
            if is_cold { cold[ai].push(per) } else { warm[ai].push(per) }
        }
        if si % 20 == 0 { eprintln!("seq {si}"); }
    }
    let med = |v: &Vec<f64>| { let mut v = v.clone(); v.sort_by(|a, b| a.partial_cmp(b).unwrap()); if v.is_empty() { f64::NAN } else { v[v.len() / 2] } };
    for (ai, (name, _)) in arms.iter().enumerate() {
        res.insert(name.clone(), serde_json::json!({
            "bpb": bits[ai] / nbytes as f64,
            "reads_per_byte": reads[ai] as f64 / (nbytes as f64),
            "warm_ns_per_byte_median": med(&warm[ai]), "cold_ns_per_byte_median": med(&cold[ai]),
            "warm_n": warm[ai].len(), "cold_n": cold[ai].len()}));
    }
    res.insert("_meta".into(), serde_json::json!({"seqs": nseq, "cold_seqs": ncold, "ctx": CTX, "sink": sink,
        "text_bytes": text.len()}));
    std::fs::write(&a[4], serde_json::to_string_pretty(&serde_json::Value::Object(res)).unwrap()).unwrap();
}
