// SPDX-License-Identifier: AGPL-3.0-only
//! One Rocket session per inference worker, never per HTTP connection.
use crate::{model::ModelOptions, npu, validation::BoardLock};
use anyhow::{Context, Result, ensure};
use std::env;

unsafe extern "C" {
    fn r05_gqa_qual(active: i32);
}

pub(super) struct Session {
    _lock: BoardLock,
}

impl Session {
    pub(super) fn open(options: &ModelOptions) -> Result<Option<Self>> {
        if !npu::n4g_rocket() {
            return Ok(None);
        }
        ensure!(
            options.chunk == 128 && options.context == 4096 && options.prefill_ubatches == 1
                && options.npu_mask == 7 && options.cpu_mask == 0xf0
                && options.speculation.window() == 0 && options.tune && options.tune_cache.is_dir(),
            "Rocket requires G1 shape, existing tuning cache and draft disabled"
        );
        for (key, value) in [("RK_NPU_S02_BACKEND", "adapter"), ("V10_PREFILL_ROCKET", "1"),
                             ("V10_N2_MASTER", "1")] {
            ensure!(env::var(key).as_deref() == Ok(value), "invalid {key}");
        }
        ensure!(env::var_os("N4G_TARGET_FIXTURE").is_none(), "test backend not allowed");
        let deadline = env::var("ROCK_USEFUL_DEADLINE_NS")?.parse::<u64>()?;
        let lock = BoardLock::acquire()?;
        std::fs::File::open("/dev/accel/accel0").context("Rocket device")?;
        npu::v812_rocket_open(c"/dev/accel/accel0", deadline, true)?;
        npu::v812_verify_partials(false);
        npu::v9_set_rocket_gqa(false);
        Ok(Some(Self { _lock: lock }))
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Err(e) = npu::v812_shadow_close() {
            eprintln!("ROCKET_CLOSE_ERROR {e:#}");
        }
    }
}

pub(super) struct Request {
    before: [u64; 4],
}

impl Request {
    pub(super) fn begin(qualify: bool) -> Self {
        npu::n4g_set_qualification(qualify);
        npu::r05_resident_qualify(qualify);
        // Same ABI as the benchmark. The worker exclusively owns the backend.
        unsafe { r05_gqa_qual(i32::from(qualify)) };
        Self { before: npu::n4g_phase_snapshot() }
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        npu::n4g_set_qualification(false);
        npu::r05_resident_qualify(false);
        unsafe { r05_gqa_qual(0) };
        let after = npu::n4g_phase_snapshot();
        eprintln!("ROCKET_REQUEST before={} after={} gqa_before={} gqa_after={} plans={} qualified={}",
                  self.before[2], after[2], self.before[3], after[3], after[0], after[1]);
    }
}
