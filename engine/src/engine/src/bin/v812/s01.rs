// SPDX-License-Identifier: AGPL-3.0-or-later
//! V9 whole-engine observation path for the existing V8-12 transport.
use anyhow::{Context, Result, ensure};
use open_rknpu2_lm_infer::{model::{self, LanguageModel, ModelOptions}, npu};
use serde_json::{Value, json};
use std::{env, fs, io::{BufWriter, Write}, path::{Path, PathBuf}, time::Instant};

const VOCAB: usize = 248320;
const DEPTH: usize = 512;
const STEPS: usize = 128;

fn progress(label: &str) -> Result<()> {
    if let Some(path) = env::var_os("ROCK_PROGRESS") { fs::write(path, label)?; }
    Ok(())
}

fn caller_affinity(cpus: std::ops::Range<usize>) -> Result<()> {
    // Only the calling thread; the existing pool keeps its own affinities.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for cpu in cpus { libc::CPU_SET(cpu, &mut set); }
        ensure!(libc::sched_setaffinity(0, std::mem::size_of_val(&set), &set) == 0,
                "set S01 caller affinity: {}", std::io::Error::last_os_error());
    }
    Ok(())
}

fn read_ids(report: &Value, key: &str, count: usize) -> Result<Vec<u32>> {
    let ids: Vec<u32> = serde_json::from_value(report[key].clone())?;
    ensure!(ids.len() == count && ids.iter().all(|&x| (x as usize) < VOCAB), "invalid {key}");
    Ok(ids)
}

fn save_rows(path: &Path, rows: &[f32]) -> Result<()> {
    let mut out = BufWriter::new(fs::File::create_new(path)?);
    for &x in rows { out.write_all(&x.to_bits().to_le_bytes())?; }
    out.flush()?;
    Ok(())
}

fn greedy(row: &[f32]) -> Result<u32> {
    ensure!(row.len() == VOCAB && row.iter().all(|x| x.is_finite()), "invalid/nonfinite logits");
    let mut top = 0;
    for (i, x) in row.iter().enumerate().skip(1) { if *x > row[top] { top = i; } }
    Ok(top as u32)
}

fn step(m: &mut dyn LanguageModel, token: u32) -> Result<&[f32]> {
    npu::v812_shadow_start()?;
    let row = m.forward(&[token])?;
    npu::v812_shadow_finish()?;
    Ok(row)
}

fn prefill(m: &mut dyn LanguageModel, history: &[u32], real: bool, map: Option<&Path>) -> Result<Option<u32>> {
    let mut seed = None;
    caller_affinity(4..8)?;
    m.prepare(DEPTH)?;
    for (i, chunk) in history.chunks_exact(128).enumerate() {
        if let Some(path) = map.filter(|_| i == 0) {
            npu::v10_capture_prefill_map(path, || m.prefill(chunk))?;
        } else if real && i == 3 { seed = Some(greedy(m.forward(chunk)?)?); }
        else { m.prefill(chunk)?; }
        progress(&format!("CPU prefill {}", (i + 1) * 128))?;
    }
    ensure!(m.position() == DEPTH, "wrong prefill position");
    m.prepare(1)?;
    Ok(seed)
}

fn rocket_prefill(m: &mut dyn LanguageModel, history: &[u32], warmup: bool, reference: Option<npu::PrefillRefOutput>) -> Result<()> {
    for (i, chunk) in history.chunks_exact(128).enumerate() {
        let verify = warmup && i == 0;
        npu::v812_verify_partials(verify);
        npu::v10_prefill_start_with_ref_output(verify, if warmup { reference } else { None })?;
        m.prefill(chunk)?;
        npu::v812_shadow_finish()?;
        progress(&format!("Rocket prefill {} {}", if warmup { "warmup" } else { "timed" }, (i + 1) * 128))?;
    }
    ensure!(m.position() == DEPTH, "wrong Rocket prefill position");
    Ok(())
}

fn prefill_stages(before: &Value, after: &Value, ns: u128) -> Result<Value> {
    let mut stages = serde_json::Map::new();
    let mut other = ns as f64 / 1e6;
    for key in ["linear_ms", "attention_ms", "gdn_ms", "cpu_ms"] {
        let millis = after[key].as_f64().with_context(|| format!("ending prefill {key}"))?
            - before[key].as_f64().with_context(|| format!("starting prefill {key}"))?;
        ensure!(millis.is_finite() && millis >= 0., "invalid prefill stage {key}");
        stages.insert(key.to_owned(), json!(millis));
        other -= millis;
    }
    ensure!(other >= 0., "invalid prefill timing coverage");
    stages.insert("other_ms".to_owned(), json!(other));
    Ok(Value::Object(stages))
}

fn open_rocket(horizon:u64, arm:&str, quiet:bool) -> Result<()> {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    ensure!(unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) } == 0, "monotonic clock");
    let now = t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64;
    npu::v9_set_rocket_gqa(arm == "N");
    npu::v812_rocket_open(c"/dev/accel/accel0", horizon.min(now + 1_490_000_000_000), quiet)?;
    progress("Rocket opened")
}

fn gate128(m:&mut dyn LanguageModel, ids:&[u32], output:&Path, horizon:u64) -> Result<()> {
    // Resolve and validate the 4–7 tune-cache keys under the launch mask.
    m.prepare(128)?;
    progress("gate128 frozen strategies prepared")?;
    caller_affinity(7..8)?;
    open_rocket(horizon,"I",true)?;
    for verify in [true,false] {
        if !verify { m.reset()?; }
        npu::v812_verify_partials(verify);
        npu::v10_prefill_start()?;
        progress(if verify {"gate128 check started"} else {"gate128 resident started"})?;
        let before = npu::v812_poll_wall_ns();
        m.prefill(&ids[..128])?;
        if !verify { eprintln!("V10_POLL {}",npu::v812_poll_wall_ns()-before); }
        npu::v812_shadow_finish()?;
        ensure!(m.position()==128,"wrong gate128 prefill position");
        progress(if verify {"gate128 check complete"} else {"gate128 resident complete"})?;
    }
    let stats=m.stats();
    let mut usage:libc::rusage=unsafe{std::mem::zeroed()};
    ensure!(unsafe{libc::getrusage(libc::RUSAGE_SELF,&mut usage)}==0,"getrusage");
    let bo=npu::v9_rocket_bo_peak();
    npu::v812_shadow_close()?;
    fs::write(output.join("gate128.json"),serde_json::to_vec_pretty(&json!({
        "cohort":"official-g1-mt19937","position":128,"passes":2,"linears_per_pass":152,
        "tune_cache_misses":stats["tune_cache_misses"],"strategy_fallback_calls":stats["strategy_fallback_calls"],
        "bo_bytes":bo,"rss_peak_kib":usage.ru_maxrss
    }))?)?;
    progress("gate128 saved")
}

pub(super) fn run() -> Result<()> {
    let setup = Instant::now();
    let mut args = env::args_os().skip(1);
    let model_path = PathBuf::from(args.next().context("model directory")?);
    let input_path = PathBuf::from(args.next().context("cohort JSON")?);
    let output = PathBuf::from(args.next().context("new output directory")?);
    let arm = args.next().context("arm")?.into_string().map_err(|_| anyhow::anyhow!("invalid arm"))?;
    let mode = args.next().context("mode")?.into_string().map_err(|_| anyhow::anyhow!("invalid mode"))?;
    let keep_logits = args.next().as_deref() == Some(std::ffi::OsStr::new("save"));
    ensure!(args.next().is_none() && matches!(arm.as_str(), "I" | "N") && matches!(mode.as_str(), "gate" | "timed" | "real" | "gate128"), "S01 scope");
    let prefill_rocket=env::var("V10_PREFILL_ROCKET").as_deref()==Ok("1");
    let reference = match env::var("V10_PREFILL_REF_OUTPUT") {
        Err(env::VarError::NotPresent) => None,
        Ok(value) if value == "fused" => Some(npu::PrefillRefOutput::Fused),
        Ok(value) if value == "all" => Some(npu::PrefillRefOutput::All),
        _ => anyhow::bail!("V10_PREFILL_REF_OUTPUT must be fused or all"),
    };
    ensure!(reference.is_none() || (prefill_rocket && mode == "timed"),
            "V10_PREFILL_REF_OUTPUT requires V10_PREFILL_ROCKET=1 and timed mode");
    ensure!((mode != "gate128" || (prefill_rocket && !keep_logits)) &&
            (!prefill_rocket || (arm == "I" && matches!(mode.as_str(), "gate128" | "timed"))),
            "V10_PREFILL_ROCKET=1 requires arm I and gate128 (without save) or timed");
    ensure!(env::var("RK_NPU_ATTN_LUT_EXP").as_deref() == Ok("0") && env::var("RK_NPU_ATTN_PIPELINE").as_deref() == Ok("0"), "explicit attention options");
    let report: Value = serde_json::from_slice(&fs::read(input_path)?)?;
    let real = mode == "real";
    let ids = if real {
        ensure!(report["history_depth"] == DEPTH && report["mtp_draft"] == 0 && report["outputs_per_run"] == 129, "G1 real protocol");
        read_ids(&report, "prompt_ids", DEPTH)?
    } else {
        ensure!(report["depth"] == DEPTH && report["token_source"] == "mt19937(seed) % vocab_size", "G1 MT19937 protocol");
        read_ids(&report, "synthetic_token_ids", DEPTH + STEPS)?
    };
    let horizon: u64 = env::var("V812_USEFUL_DEADLINE_NS")?.parse()?;
    let cache = PathBuf::from(env::var_os("V812_TUNE_CACHE").context("frozen tune cache")?);
    fs::create_dir(&output)?;
    progress("load start")?;
    let mut m = model::load(ModelOptions {
        path: model_path, context:4096, chunk:128, prefill_ubatches:1, threads:4, npu_mask:7, cpu_mask:0xf0,
        tune:true, tune_search:false, compress_w8a8:false, tune_cache:cache, attention_tile:512,
        vision_dtype:Default::default(), checkpoints:Default::default(), experts:Default::default(), speculation:Default::default(),
    })?;
    ensure!(m.info().vocab_size == VOCAB && m.stats()["speculation_enabled"] == false, "wrong S01 model");
    progress("model loaded")?;
    if mode == "gate128" { return gate128(m.as_mut(),&ids,&output,horizon); }
    let setup_ns = setup.elapsed().as_nanos();
    let map = (env::var("V10_PREFILL_MAP").as_deref() == Ok("1")).then(|| output.join("prefill-map.csv"));
    if prefill_rocket {
        caller_affinity(4..8)?;
        m.prepare(DEPTH)?;
        progress("Rocket prefill frozen strategies prepared")?;
        caller_affinity(7..8)?;
        open_rocket(horizon, &arm, true)?;
    }
    let before_prefill = if mode == "timed" { Some(m.stats()) } else { None };
    let ppoll = if prefill_rocket { npu::v812_poll_wall_ns() } else { 0 };
    let at = Instant::now();
    let seed = if prefill_rocket {
        rocket_prefill(m.as_mut(), &ids[..DEPTH], true, reference)?;
        None
    } else {
        prefill(m.as_mut(), &ids[..DEPTH], real, map.as_deref())?
    };
    let warmup_prefill_ns = at.elapsed().as_nanos();
    let warmup_prefill_ppoll_ns = if prefill_rocket { npu::v812_poll_wall_ns() - ppoll } else { 0 };
    let warmup_prefill_stage_ms = before_prefill.as_ref()
        .map(|before| prefill_stages(before, &m.stats(), warmup_prefill_ns)).transpose()?;
    if !prefill_rocket { open_rocket(horizon,&arm,mode!="gate")?; }
    if mode == "gate" {
        npu::v812_linear_binding::begin()?;
        npu::v812_verify_partials(true);
        let row = step(m.as_mut(), ids[DEPTH])?;
        let top = greedy(row)?;
        npu::v812_linear_binding::finish(&output.join("dispatch.csv"))?;
        save_rows(&output.join("logits.f32le"), row)?;
        npu::v812_shadow_close()?;
        fs::write(output.join("gate.json"), serde_json::to_vec(&json!({"arm":arm,"position":DEPTH+1,"linears":153,"integer_partials_exact":true,"finite_logits":true,"top1":top}))?)?;
        return progress("gate accepted");
    }
    if real {
        let mut generated = vec![seed.context("no prompt seed")?];
        for i in 0..STEPS {
            // First native forward builds the resident plans. Keep it exact too.
            npu::v812_verify_partials(i == 0);
            generated.push(greedy(step(m.as_mut(), generated[i])?)?);
            if i % 8 == 0 { progress(&format!("real token {}", i+1))?; }
        }
        npu::v812_shadow_close()?;
        fs::write(output.join("ids.json"), serde_json::to_vec(&generated)?)?;
        return progress("real complete");
    }
    let mut logits = if keep_logits { Vec::with_capacity(STEPS * VOCAB) } else { Vec::new() };
    let at = Instant::now();
    for (i, &token) in ids[DEPTH..].iter().enumerate() {
        npu::v812_verify_partials(i == 0);
        let row = step(m.as_mut(), token)?;
        if i == 0 { greedy(row)?; }
        if keep_logits { logits.extend_from_slice(row); }
        if i % 8 == 0 { progress(&format!("warmup token {}", i+1))?; }
    }
    let warmup_decode_ns = at.elapsed().as_nanos();
    progress("warmup complete")?;
    m.reset()?;
    let before_prefill = m.stats();
    let ppoll = if prefill_rocket { npu::v812_poll_wall_ns() } else { 0 };
    let at = Instant::now();
    if prefill_rocket {
        m.prepare(DEPTH)?;
        rocket_prefill(m.as_mut(), &ids[..DEPTH], false, None)?;
    } else {
        prefill(m.as_mut(), &ids[..DEPTH], false, None)?;
    }
    let prefill_ns = at.elapsed().as_nanos();
    let prefill_ppoll_ns = if prefill_rocket { npu::v812_poll_wall_ns() - ppoll } else { 0 };
    let prefill_stage_ms = prefill_stages(&before_prefill, &m.stats(), prefill_ns)?;
    // The second CPU prefill widened the mask after the bridge cached its pin.
    // Restore the exclusive caller mask before starting the stopwatch.
    caller_affinity(7..8)?;
    let before = m.stats();
    npu::v812_verify_partials(false);
    progress("timed 128-token decode started")?;
    let mut cumulative = Vec::with_capacity(STEPS);
    let ppoll = npu::v812_poll_wall_ns();
    let cpu = super::gate::cpu_ns()?;
    let wall = Instant::now();
    for &token in &ids[DEPTH..] {
        step(m.as_mut(), token)?;
        cumulative.push(wall.elapsed().as_nanos());
    }
    let cpu_ns = super::gate::cpu_ns()? - cpu;
    let ppoll_wall_ns = npu::v812_poll_wall_ns() - ppoll;
    progress("timed 128-token decode complete")?;
    let after = m.stats();
    let delta = |key: &str| -> Result<f64> {
        let dt = after[key].as_f64().with_context(|| format!("ending {key}"))? - before[key].as_f64().with_context(|| format!("starting {key}"))?;
        ensure!(dt.is_finite() && dt >= 0., "invalid stage {key}");
        Ok(dt)
    };
    let linear = delta("linear_ms")? + delta("head_ms")?;
    let attention = delta("attention_ms")?;
    let gdn = delta("gdn_ms")?;
    let total = *cumulative.last().context("empty timing")? as f64 / 1e6;
    let other = total - linear - attention - gdn;
    ensure!(other >= 0. && after["position"] == DEPTH + STEPS, "invalid timing coverage");
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    ensure!(unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } == 0, "getrusage");
    let bo = npu::v9_rocket_bo_peak();
    npu::v812_shadow_close()?;
    fs::write(output.join("timing.json"), serde_json::to_vec_pretty(&json!({
        "configuration":arm,"cohort":"official-g1-mt19937","history_depth":DEPTH,"mtp_draft":0,
        "setup_ns":setup_ns,"warmup_prefill_ns":warmup_prefill_ns,"warmup_decode_ns":warmup_decode_ns,"prefill_ns":prefill_ns,
        "warmup_prefill_stage_ms":warmup_prefill_stage_ms,"prefill_stage_ms":prefill_stage_ms,
        "prefill_ppoll_ns":prefill_ppoll_ns,"warmup_prefill_ppoll_ns":warmup_prefill_ppoll_ns,
        "wall_cumulative_ns":cumulative,"process_cpu_ns":cpu_ns,"ppoll_wall_ns":ppoll_wall_ns,
        "linear_ms":linear,"attention_ms":attention,"gdn_ms":gdn,"other_ms":other,"wall_ms":total,"throughput_tps":128000./total,
        "stage_wall_overlap_ms":0,"rss_peak_kib":usage.ru_maxrss,"bo_bytes":bo,
        "tune_cache_misses":after["tune_cache_misses"],"strategy_fallback_calls":after["strategy_fallback_calls"]
    }))?)?;
    if keep_logits {
        // Auxiliary capture; a storage/diagnostic failure does not discard a completed stopwatch.
        if let Err(e) = save_rows(&output.join("logits.f32le"), &logits) { eprintln!("S01 LOGITS SAVE: {e:#}"); }
    }
    progress("timing saved")?;
    Ok(())
}
