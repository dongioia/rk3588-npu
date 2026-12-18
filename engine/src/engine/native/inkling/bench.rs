// SPDX-License-Identifier: AGPL-3.0-only
use rk_inkling_cpu as inkling;
use std::{ffi::CString, fs, time::Instant};
fn main() {
    let a: Vec<_> = std::env::args().collect();
    let file = CString::new(a[1].as_bytes()).unwrap();
    let input = fs::read(&a[2]).unwrap();
    let ids: Vec<_> = input
        .chunks_exact(4)
        .map(|t| i32::from_le_bytes(t.try_into().unwrap()))
        .collect();
    let mut model = unsafe { inkling::Session::open(&file, a[3].parse().unwrap()) }.unwrap();
    model.reset();
    #[cfg(feature = "adaptive")]
    if let Some(mib) = a.get(4) {
        model.set_expert_cache(mib.parse().unwrap()).unwrap();
    }
    let mut next = 0;
    for j in 0..17 {
        let start = Instant::now();
        let (z, t) = model
            .logits(if j == 0 {
                &ids[..128]
            } else {
                std::slice::from_ref(&next)
            })
            .unwrap();
        next = z
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as i32;
        println!(
            "{j} {next} {} {} {} {} {}",
            start.elapsed().as_secs_f64(),
            t[0],
            t[1],
            t[2],
            t[3]
        );
    }
}
