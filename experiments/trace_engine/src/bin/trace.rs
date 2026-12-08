//! native run of the trace engine: trace <core.f32> <q> <atoms> <text> <nbytes> <out.f32>  (writes every byte's logits)
use trace_engine::*;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).unwrap();
    let core: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut e = Engine::new(core, a[2].parse().unwrap(), a[3].parse().unwrap());
    let text = std::fs::read(&a[4]).unwrap();
    let n: usize = a[5].parse().unwrap();
    let mut out = Vec::new();
    let t0 = std::time::Instant::now();
    for &b in &text[..n] {
        e.step(b);
        for v in &e.logits { out.extend_from_slice(&v.to_le_bytes()); }
    }
    eprintln!("{} bytes in {:.3} s", n, t0.elapsed().as_secs_f64());
    std::fs::write(&a[6], out).unwrap();
}
