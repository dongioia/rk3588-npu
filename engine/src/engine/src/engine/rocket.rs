// SPDX-License-Identifier: AGPL-3.0-only
//! One Rocket session per inference worker, never per HTTP connection.
use crate::{
    model::{LanguageModel, ModelOptions, SpeculativeType},
    npu,
    sampling::{Sampler, SamplingParams},
    validation::BoardLock,
};
use anyhow::{Context, Result, ensure};
use std::{env, fs::File, io::Write, path::Path, sync::{Arc, atomic::AtomicBool}};

unsafe extern "C" {
    fn r05_gqa_qual(active: i32);
}

/// Wakeup latency requested from the kernel while a request runs.
/// Deep idle (cpu-sleep, 220 us exit) otherwise delays every NPU completion.
const CPU_LATENCY_US: i32 = 100;

/// Value that returns a request to "no constraint".
const CPU_LATENCY_NONE: i32 = -1;

/// One request on the kernel's CPU latency device. The kernel also drops it
/// when the last copy of the descriptor is closed. It stays held if a device
/// failure parks the worker.
struct CpuLatency {
    device: Arc<File>,
}

impl CpuLatency {
    fn hold(device: &Arc<File>, us: i32) -> std::io::Result<Self> {
        device.as_ref().write_all(&us.to_ne_bytes())?;
        Ok(Self { device: device.clone() })
    }
}
impl Drop for CpuLatency {
    fn drop(&mut self) {
        if let Err(error) = self.device.as_ref().write_all(&CPU_LATENCY_NONE.to_ne_bytes()) {
            eprintln!("ROCKET_CPU_LATENCY release: {error}");
        }
    }
}

/// The device is normally writable by root only. A supervisor can open it and
/// pass the descriptor in RK_CPU_LATENCY_FD. Opening it constrains nothing.
fn cpu_latency_device() -> Result<File> {
    use std::os::fd::{BorrowedFd, RawFd};
    let Ok(fd) = env::var("RK_CPU_LATENCY_FD") else {
        return Ok(File::options().write(true).open("/dev/cpu_dma_latency")?);
    };
    let fd: RawFd = fd.parse().context("invalid RK_CPU_LATENCY_FD")?;
    ensure!(
        std::fs::read_link(format!("/proc/self/fd/{fd}"))? == Path::new("/dev/cpu_dma_latency"),
        "descriptor {fd} is not the CPU latency device"
    );
    // The link above proves that the descriptor is open. This duplicates it.
    let device = unsafe { BorrowedFd::borrow_raw(fd) }.try_clone_to_owned()?;
    Ok(device.into())
}

/// RK_CPU_LATENCY_US overrides the default; "off" leaves the idle policy alone.
fn cpu_latency_us(setting: Option<&str>) -> Result<Option<i32>> {
    match setting {
        None => Ok(Some(CPU_LATENCY_US)),
        Some("off") => Ok(None),
        Some(value) => {
            let us = value.parse().context("invalid RK_CPU_LATENCY_US")?;
            ensure!((1..=10_000).contains(&us), "RK_CPU_LATENCY_US must be off or 1..10000");
            Ok(Some(us))
        }
    }
}

pub(super) struct Session {
    _lock: BoardLock,
    latency: Option<(Arc<File>, i32)>,
}

impl Session {
    pub(super) fn open(options: &ModelOptions) -> Result<Option<Self>> {
        if !npu::n4g_rocket() {
            return Ok(None);
        }
        ensure!(
            options.chunk == 128 && options.context == 4096 && options.prefill_ubatches == 1
                && options.npu_mask == 7 && options.cpu_mask == 0xf0
                && options.tune && options.tune_cache.is_dir(),
            "Rocket requires G1 shape and existing tuning cache"
        );
        // The warm-up verifies fixed row counts, so a confidence cutoff could stop it.
        ensure!(options.speculation.p_min == 0., "Rocket does not support a draft confidence cutoff");
        let draft = options.speculation.window();
        ensure!(
            draft == 0 || (draft == 1 && options.speculation.kind == SpeculativeType::DraftMtp),
            "Rocket supports no draft or one MTP token"
        );
        if draft == 1 {
            // The defaults upload the draft weights on every call and verify
            // two rows as two jobs. Both are slower than decoding without a draft.
            for (key, value) in [("N4I_FP16", "B"), ("N4J_M2", "B")] {
                ensure!(env::var(key).as_deref() == Ok(value), "MTP on Rocket requires {key}={value}");
            }
        }
        for (key, value) in [("RK_NPU_S02_BACKEND", "adapter"), ("V10_PREFILL_ROCKET", "1"),
                             ("V10_N2_MASTER", "1")] {
            ensure!(env::var(key).as_deref() == Ok(value), "invalid {key}");
        }
        ensure!(env::var_os("N4G_TARGET_FIXTURE").is_none(), "test backend not allowed");
        let latency = match cpu_latency_us(env::var("RK_CPU_LATENCY_US").ok().as_deref())? {
            // Without access the service is slower, not wrong.
            Some(us) => cpu_latency_device()
                .inspect_err(|e| eprintln!("ROCKET_CPU_LATENCY unavailable: {e:#}"))
                .ok()
                .map(|device| (Arc::new(device), us)),
            None => None,
        };
        let deadline = env::var("ROCK_USEFUL_DEADLINE_NS")?.parse::<u64>()?;
        let lock = BoardLock::acquire()?;
        std::fs::File::open("/dev/accel/accel0").context("Rocket device")?;
        npu::v812_rocket_open(c"/dev/accel/accel0", deadline, true)?;
        npu::v812_verify_partials(false);
        npu::v9_set_rocket_gqa(false);
        Ok(Some(Self { _lock: lock, latency }))
    }

    /// Start a request. Losing the latency request costs speed, never results.
    pub(super) fn request(&self) -> Request {
        self.begin("ROCKET_REQUEST", false)
    }

    fn begin(&self, label: &'static str, qualify: bool) -> Request {
        let latency = self.latency.as_ref().and_then(|(device, us)| {
            CpuLatency::hold(device, *us)
                .inspect_err(|e| eprintln!("ROCKET_CPU_LATENCY unavailable: {e}"))
                .ok()
        });
        Request::begin(label, qualify, latency)
    }

    /// Qualify and bind every plan before the first request. The exactness
    /// gate refuses a plan first used later and the worker cannot recover.
    pub(super) fn warm_up(&self, model: &mut dyn LanguageModel, text: &[u32]) -> Result<()> {
        let start = std::time::Instant::now();
        let request = self.begin("ROCKET_WARMUP", true);
        bind_plans(model, text)?;
        drop(request);
        eprintln!("ROCKET_WARMUP seconds={:.3}", start.elapsed().as_secs_f64());
        Ok(())
    }
}

/// One 128-row block, one single row and, with a draft, two verified pairs and
/// the one-row round that ends an even-length answer. The pairs commit one row
/// and two rows, so rejection and acceptance both run.
fn bind_plans(model: &mut dyn LanguageModel, text: &[u32]) -> Result<()> {
    ensure!(!text.is_empty(), "empty warm-up text");
    let tokens: Vec<u32> = text.iter().copied().cycle().take(130).collect();
    let cancel = AtomicBool::new(false);
    model.reset()?;
    model.reserve(tokens.len() + 4)?;
    model.prepare(128)?;
    model.forward_cancellable(&tokens[..128], &cancel)?;
    model.forward_cancellable(&tokens[128..129], &cancel)?;
    if model.speculation_window() > 0 {
        let params = SamplingParams { temperature: 0., ..Default::default() };
        let mut sampler = Sampler::new(params, model.info().vocab_size, &tokens)?;
        for (rows, commit) in [(2, 1), (2, 2), (1, 1)] {
            let round = crate::speculative::run_round(model, &mut sampler, tokens[129], rows, &cancel)?;
            ensure!(round.inputs.len() == rows, "warm-up verified {} rows", round.inputs.len());
            model.finish_verification(commit)?;
        }
    }
    model.reset()
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Err(e) = npu::v812_shadow_close() {
            eprintln!("ROCKET_CLOSE_ERROR {e:#}");
        }
    }
}

pub(super) struct Request {
    label: &'static str,
    before: [u64; 4],
    latency: Option<CpuLatency>,
}

impl Request {
    fn begin(label: &'static str, qualify: bool, latency: Option<CpuLatency>) -> Self {
        npu::n4g_set_qualification(qualify);
        npu::r05_resident_qualify(qualify);
        // Same ABI as the benchmark. The worker exclusively owns the backend.
        unsafe { r05_gqa_qual(i32::from(qualify)) };
        Self { label, before: npu::n4g_phase_snapshot(), latency }
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        self.latency.take();
        npu::n4g_set_qualification(false);
        npu::r05_resident_qualify(false);
        unsafe { r05_gqa_qual(0) };
        let after = npu::n4g_phase_snapshot();
        eprintln!("{} before={} after={} gqa_before={} gqa_after={} plans={} qualified={}",
                  self.label, self.before[2], after[2], self.before[3], after[3], after[0], after[1]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelInfo;

    /// Records the shapes that reach the device.
    struct Recorder {
        info: ModelInfo,
        logits: Vec<f32>,
        window: usize,
        position: usize,
        pending: usize,
        calls: Vec<(&'static str, usize)>,
    }
    impl LanguageModel for Recorder {
        fn info(&self) -> &ModelInfo { &self.info }
        fn position(&self) -> usize { self.position }
        fn reset(&mut self) -> Result<()> { self.position = 0; Ok(()) }
        fn prepare(&mut self, _: usize) -> Result<()> { Ok(()) }
        fn stats(&self) -> serde_json::Value { serde_json::Value::Null }
        fn speculation_window(&self) -> usize { self.window }
        fn forward(&mut self, tokens: &[u32]) -> Result<&[f32]> {
            self.calls.push(("forward", tokens.len()));
            self.position += tokens.len();
            Ok(&self.logits[..4])
        }
        fn draft_logits(&mut self, _: u32, _: &AtomicBool) -> Result<&[f32]> {
            self.calls.push(("draft", 1));
            Ok(&self.logits[..4])
        }
        fn verify_tokens(&mut self, tokens: &[u32], _: &AtomicBool) -> Result<&[f32]> {
            self.calls.push(("verify", tokens.len()));
            self.pending = tokens.len();
            Ok(&self.logits[..4 * tokens.len()])
        }
        fn finish_verification(&mut self, consumed: usize) -> Result<()> {
            ensure!((1..=self.pending).contains(&consumed), "commit boundary");
            self.calls.push(("commit", consumed));
            self.position += consumed;
            self.pending = 0;
            Ok(())
        }
    }
    fn recorder(window: usize) -> Recorder {
        let info = ModelInfo {
            id: "recorder".into(),
            architecture: "recorder".into(),
            context: 4096,
            vocab_size: 4,
            eos_tokens: vec![],
        };
        Recorder { info, logits: vec![0., 1., 0., 0., 0., 1., 0., 0.], window, position: 0,
                   pending: 0, calls: vec![] }
    }

    #[test]
    fn warm_up_reaches_every_target_shape_and_leaves_no_state() {
        let mut plain = recorder(0);
        bind_plans(&mut plain, &[1, 2, 3]).unwrap();
        assert_eq!(plain.calls, [("forward", 128), ("forward", 1)]);
        assert_eq!(plain.position, 0);
        let mut draft = recorder(1);
        bind_plans(&mut draft, &[1, 2, 3]).unwrap();
        assert_eq!(draft.calls, [("forward", 128), ("forward", 1),
            ("draft", 1), ("verify", 2), ("commit", 1),
            ("draft", 1), ("verify", 2), ("commit", 2),
            ("verify", 1), ("commit", 1)]);
        assert_eq!((draft.position, draft.pending), (0, 0));
        assert!(bind_plans(&mut draft, &[]).is_err());
    }

    #[test]
    fn latency_request_is_released_with_the_guard() {
        let path = env::temp_dir().join(format!("rk-latency-{}", std::process::id()));
        let device = Arc::new(File::create(&path).unwrap());
        let written = || -> Vec<i32> {
            let bytes = std::fs::read(&path).unwrap();
            bytes.chunks_exact(4).map(|b| i32::from_ne_bytes(b.try_into().unwrap())).collect()
        };
        let request = CpuLatency::hold(&device, 100).unwrap();
        assert_eq!(written(), [100]);
        drop(request);
        assert_eq!(written(), [100, -1]);
        drop(CpuLatency::hold(&device, 250).unwrap());
        assert_eq!(written(), [100, -1, 250, -1]);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn latency_setting_rejects_zero_and_garbage() {
        assert_eq!(cpu_latency_us(None).unwrap(), Some(CPU_LATENCY_US));
        assert_eq!(cpu_latency_us(Some("off")).unwrap(), None);
        assert_eq!(cpu_latency_us(Some("250")).unwrap(), Some(250));
        for bad in ["0", "-1", "", "100us", "10001"] {
            assert!(cpu_latency_us(Some(bad)).is_err(), "{bad}");
        }
    }
}
