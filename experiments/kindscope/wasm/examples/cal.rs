//! The engine against GoldWorm v6's published score: bits per byte over the model card's outer-validation positions,
//! under the windowing of `../cal1.py` (CAL-1, check C1). Native, CPU threads.
//! Usage: cargo run --release --example cal -- <model.safetensors> <TinyStories-valid.txt> [threads]
use kindscope_engine::*;
use std::sync::Arc;

const OUTER: (usize, usize) = (17_764_697, 19_447_282);
const TARGET: f64 = 1.007349040026128;
const NAMES: [&str; 8] = ["ln1.weight", "ln1.bias", "attn.qkv.weight", "attn.proj.weight", "ln2.weight", "ln2.bias", "mlp.fc.weight", "mlp.proj.weight"];

fn tensor_name(id: usize) -> String {
    match id {
        0 => "wte.weight".into(),
        1 => "wpe.weight".into(),
        i if i < 2 + 8 * NL => format!("blocks.{}.{}", (i - 2) / 8, NAMES[(i - 2) % 8]),
        i if i == 2 + 8 * NL => "ln_f.weight".into(),
        i if i == 3 + 8 * NL => "ln_f.bias".into(),
        _ => "head.weight".into(),
    }
}

/// The two data offsets of a named tensor, read from the safetensors header without a JSON library.
fn offsets(header: &str, name: &str) -> (usize, usize) {
    let k = header.find(&format!("\"{}\":", name)).expect("tensor in header");
    let rest = &header[k..];
    let o = rest.find("\"data_offsets\":[").expect("offsets") + 16;
    let end = rest[o..].find(']').unwrap();
    let mut it = rest[o..o + end].split(',').map(|s| s.trim().parse::<usize>().unwrap());
    (it.next().unwrap(), it.next().unwrap())
}

fn load(path: &str) -> Engine {
    let b = std::fs::read(path).expect("model file");
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let header = std::str::from_utf8(&b[8..8 + n]).unwrap();
    let mut e = Engine::new();
    for id in 0..NT {
        let (a, z) = offsets(header, &tensor_name(id));
        let src = &b[8 + n + a..8 + n + z];
        assert_eq!(src.len(), e.w[id].len() * 4, "{}", tensor_name(id));
        for (v, c) in e.w[id].iter_mut().zip(src.chunks_exact(4)) {
            *v = f32::from_le_bytes(c.try_into().unwrap());
        }
    }
    e.sync_all();
    e
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let threads: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(8);
    let data = Arc::new(std::fs::read(&a[2]).expect("corpus"));
    assert_eq!(data.len(), OUTER.1, "corpus length");
    let pos: Vec<usize> = (0..=(OUTER.1 - 1 - OUTER.0 - 8) / 13).map(|k| OUTER.0 + 8 + k * 13).collect();
    let windows: Arc<Vec<Vec<usize>>> = Arc::new(pos.chunks(16).map(|c| c.to_vec()).collect());
    let t0 = std::time::Instant::now();
    let mut handles = Vec::new();
    for th in 0..threads {
        let (data, windows, path) = (data.clone(), windows.clone(), a[1].clone());
        handles.push(std::thread::spawn(move || {
            let mut e = load(&path);
            let mut out: Vec<(usize, f64)> = Vec::new();
            for (wi, blk) in windows.iter().enumerate() {
                if wi % threads != th {
                    continue;
                }
                let last = *blk.last().unwrap();
                let w0 = OUTER.0.max(last + 1 - CTX);
                let t = last + 1 - w0;
                e.tokens[..t].copy_from_slice(&data[w0..last + 1]);
                e.t = t;
                e.forward();
                for &p in blk {
                    let off = p - w0 - 1;
                    let l = &e.logits[off * V..(off + 1) * V];
                    let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                    let s: f64 = l.iter().map(|v| (*v as f64 - mx).exp()).sum();
                    out.push((p, -((l[data[p] as usize] as f64) - mx - s.ln()) / std::f64::consts::LN_2));
                }
            }
            out
        }));
    }
    let mut all: Vec<(usize, f64)> = handles.into_iter().flat_map(|h| h.join().unwrap()).collect();
    all.sort_by_key(|x| x.0);
    let bpb = all.iter().map(|x| x.1).sum::<f64>() / all.len() as f64;
    println!("{{\"positions\": {}, \"first\": {}, \"last\": {}, \"bpb\": {:.12}, \"target\": {:.12}, \"abs_diff\": {:.3e}, \"threads\": {}, \"wall_sec\": {:.1}}}",
        all.len(), all[0].0, all[all.len() - 1].0, bpb, TARGET, (bpb - TARGET).abs(), threads, t0.elapsed().as_secs_f64());
}
