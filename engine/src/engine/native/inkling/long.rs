// SPDX-License-Identifier: AGPL-3.0-only
use rk_inkling_cpu::{Session, VOCAB};
use std::{env, ffi::CString, fs, time::Instant};

fn main() {
    let a: Vec<_> = env::args().collect();
    let file = CString::new(a[1].as_bytes()).unwrap();
    let mut model = unsafe { Session::open(&file, 0) }.unwrap();
    let input = fs::read(format!("{}/long.i32", a[2])).unwrap();
    assert_eq!(input.len(), 8192);
    let ids: Vec<_> = input.chunks_exact(4).map(|t| i32::from_le_bytes(t.try_into().unwrap())).collect();
    let mut pos = 0;
    while pos < ids.len() {
        let n = if pos == 1024 { 1 } else { 128 - pos % 128 };
        let start = Instant::now();
        let (actual, _) = model.logits(&ids[pos..pos+n]).unwrap();
        let elapsed = start.elapsed().as_secs_f64();
        pos += n;
        let reference = fs::read(format!("{}/{pos}.f32", a[2])).unwrap();
        assert_eq!(reference.len(), VOCAB * 4);
        let mut max_err = 0f32;
        let (mut top_a,mut top_b) = (0,0);
        let mut best = f32::NEG_INFINITY;
        for (i, chunk) in reference.chunks_exact(4).enumerate() {
            let b=f32::from_le_bytes(chunk.try_into().unwrap());
            assert!(b.is_finite() && actual[i].is_finite());
            if actual[i] > actual[top_a] { top_a = i; }
            if b > best { best=b; top_b=i; }
            max_err=max_err.max((actual[i]-b).abs());
        }
        println!("{pos} {max_err} {} {elapsed}", top_a==top_b);
        assert!(top_a==top_b && max_err<=0.001);
    }
    assert!(model.logits(&[0]).is_err());
}
