// SPDX-License-Identifier: AGPL-3.0-only
//! Experimental CPU and optional Vulkan execution for the pinned Inkling 2 Mini GGUF.
use std::ffi::{CStr, c_char, c_void};
use std::ptr::NonNull;

pub const VOCAB: usize = 200058;
pub const CONTEXT: usize = 2048;

fn visits() -> [[u8; 2]; 48] {
    std::array::from_fn(|i| {
        let p = match i {
            0..6 => i,
            6..42 => 6 + (i - 6) % 12,
            _ => i - 24,
        };
        let state = if (18..42).contains(&i) { i + 6 } else { p };
        [p as u8, state as u8]
    })
}

pub type Trace = unsafe extern "C" fn(i32, *const f32, i32);
unsafe extern "C" {
    fn ink_open(file: *const c_char, threads: i32) -> *mut c_void;
    fn ink_close(s: *mut c_void);
    #[cfg(feature = "token")]
    fn ink_token(s: *mut c_void, mode: i32) -> i32;
    #[cfg(feature = "adaptive")]
    fn ink_cache(s: *mut c_void, mib: usize) -> i32;
    #[cfg(feature = "placement")]
    fn ink_placement(s: *mut c_void, enabled: bool) -> i32;
    #[cfg(feature = "placement")]
    fn ink_counts(s: *mut c_void, values: *mut u64);
    fn ink_reset(s: *mut c_void);
    fn ink_run(
        s: *mut c_void,
        ids: *const i32,
        n: i32,
        plan: *const u8,
        out: *mut f32,
        trace: Option<Trace>,
        times: *mut f64,
    ) -> i32;
}

pub struct Session {
    raw: NonNull<c_void>,
    pos: usize,
}

impl Session {
    /// # Safety
    /// Verify the GGUF against the Unsloth SHA-256 in components.yaml first.
    /// Keep the mapped file immutable until this session is dropped.
    pub unsafe fn open(path: &CStr, threads: i32) -> Result<Self, &'static str> {
        let raw = NonNull::new(unsafe { ink_open(path.as_ptr(), threads) }).ok_or("open failed")?;
        Ok(Self { raw, pos: 0 })
    }

    /// Configure the IQ3 gate cache before prefill. Zero restores plain GGML.
    /// With automatic threading, a positive budget enables seven MoE
    /// workers in decode and eight on the 127-token tail on RK3588.
    /// Reset keeps the packed weights. Reconfiguring clears the cache.
    #[cfg(feature = "adaptive")]
    pub fn set_expert_cache(&mut self, mib: usize) -> Result<(), &'static str> {
        if unsafe { ink_cache(self.raw.as_ptr(), mib) } != 0 {
            return Err("configure up to 512 MiB at a clean session boundary");
        }
        Ok(())
    }

    /// Select the single-row expert kernels after configuring the four-worker
    /// adaptive session. Disable both to recover the original ARM path.
    #[cfg(feature = "token")]
    pub fn set_token_experts(&mut self, gate: bool, down: bool) -> Result<(), &'static str> {
        let mode = i32::from(gate) | (i32::from(down) << 1);
        if unsafe { ink_token(self.raw.as_ptr(), mode) } != 0 {
            return Err("configure an idle four-worker adaptive session first");
        }
        Ok(())
    }

    /// Opt in at a clean request boundary after configuring a four-thread cache.
    #[cfg(feature = "placement")]
    pub fn set_placement(&mut self, enabled: bool) -> Result<(), &'static str> {
        if unsafe { ink_placement(self.raw.as_ptr(), enabled) } != 0 {
            return Err("placement unavailable or session busy");
        }
        Ok(())
    }

    /// Eligible layer visits, bank fills, GPU dispatches, routed rows, shape misses.
    #[cfg(feature = "placement")]
    pub fn placement_counts(&self) -> [u64; 5] {
        let mut v = [0; 5];
        unsafe { ink_counts(self.raw.as_ptr(), v.as_mut_ptr()) };
        v
    }

    pub fn reset(&mut self) {
        unsafe { ink_reset(self.raw.as_ptr()) };
        self.pos = 0;
    }

    pub fn logits(&mut self, ids: &[i32]) -> Result<(Vec<f32>, [f64; 4]), &'static str> {
        self.run(ids, None)
    }

    /// # Safety
    /// The callback must not unwind, retain the pointer or mutate model state.
    /// It receives a slot index, a transient slice pointer and its length.
    pub unsafe fn trace(
        &mut self,
        ids: &[i32],
        trace: Trace,
    ) -> Result<(Vec<f32>, [f64; 4]), &'static str> {
        self.run(ids, Some(trace))
    }

    fn run(
        &mut self,
        ids: &[i32],
        trace: Option<Trace>,
    ) -> Result<(Vec<f32>, [f64; 4]), &'static str> {
        if !(1..=128).contains(&ids.len())
            || self.pos + ids.len() > CONTEXT
            || ids.iter().any(|&t| !(0..VOCAB as i32).contains(&t))
        {
            return Err("invalid batch");
        }
        let mut out = vec![0.; VOCAB];
        let mut times = [0.; 4];
        let plan = visits();
        let rc = unsafe {
            ink_run(
                self.raw.as_ptr(),
                ids.as_ptr(),
                ids.len() as i32,
                plan.as_flattened().as_ptr(),
                out.as_mut_ptr(),
                trace,
                times.as_mut_ptr(),
            )
        };
        if rc != 0 || !out.iter().all(|v| v.is_finite()) {
            self.reset();
            return Err("graph failed, state cleared");
        }
        self.pos += ids.len();
        Ok((out, times))
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        unsafe { ink_close(self.raw.as_ptr()) }
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn loop_layout() {
        let plan = super::visits();
        let mut counts = [0; 24];
        let mut seen = [false; 48];
        for [p, s] in plan {
            counts[p as usize] += 1;
            assert!(!seen[s as usize]);
            seen[s as usize] = true;
        }
        assert_eq!(
            counts,
            [
                1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1
            ]
        );
        assert_eq!(plan[18], [6, 24]);
        assert_eq!(plan[30], [6, 36]);
        assert_eq!(plan[42], [18, 18]);
    }
}
