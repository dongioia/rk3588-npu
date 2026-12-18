// SPDX-License-Identifier: AGPL-3.0-only
use rk_inkling_cpu as inkling;
use std::{cell::RefCell, ffi::CString, fs, time::Instant};
thread_local! { static LABEL: RefCell<String> = RefCell::new(String::new()); }
unsafe extern "C" fn trace(slot: i32, data: *const f32, len: i32) {
    let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), len as usize * 4) };
    LABEL.with(|l| fs::write(format!("{}l_out-{slot}", l.borrow()), bytes).unwrap());
}
fn main() {
    let a: Vec<_> = std::env::args().collect();
    let file = CString::new(a[1].as_bytes()).unwrap();
    let input = fs::read(&a[2]).unwrap();
    let ids: Vec<_> = input
        .chunks_exact(4)
        .map(|t| i32::from_le_bytes(t.try_into().unwrap()))
        .collect();
    let mut model = unsafe { inkling::Session::open(&file, a[3].parse().unwrap()) }.unwrap();
    assert!(model.logits(&[-1]).is_err() && model.logits(&[]).is_err());
    #[cfg(feature = "adaptive")]
    if let Some(mib) = a.get(5) {
        assert!(model.set_expert_cache(513).is_err());
        model.set_expert_cache(0).unwrap();
        model.set_expert_cache(mib.parse().unwrap()).unwrap();
    }
    let capture = a[4] == "trace";
    for n in [8, 128] {
        model.reset();
        for j in 0..3 {
            let prefix = format!("{n}_{j}_");
            LABEL.with(|l| *l.borrow_mut() = prefix.clone());
            let step = if j == 0 {
                &ids[..n]
            } else {
                &ids[n + j - 1..n + j]
            };
            let start = Instant::now();
            let (z, t) = if capture {
                unsafe { model.trace(step, trace) }
            } else {
                model.logits(step)
            }
            .unwrap();
            let elapsed = start.elapsed().as_secs_f64();
            #[cfg(feature = "adaptive")]
            if a.get(5).is_some() {
                assert!(model.set_expert_cache(0).is_err());
            }
            let best = z
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            println!(
                "{prefix} {best} {elapsed} {} {} {} {}",
                t[0], t[1], t[2], t[3]
            );
            fs::write(
                prefix + "logits",
                z.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
            )
            .unwrap();
        }
    }
}
