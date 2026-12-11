//! Untimed reference execution of the original dense G1 forward.
use anyhow::{Context, Result, ensure};
use open_rknpu2_lm_infer::model::{self, ModelOptions};
use serde_json::{Value,json};
use std::{env,fs,io::{BufWriter,Write},path::PathBuf};

#[path="v812/gate.rs"] mod gate;
#[path="v812/s01.rs"] mod s01;
fn main() -> Result<()> {
    if env::var("V9_S01").as_deref() == Ok("1") { return s01::run(); }
    let setup=std::time::Instant::now();
    let mut args=env::args_os().skip(1);
    let model_path=PathBuf::from(args.next().context("model directory")?);
    let report_path=PathBuf::from(args.next().context("official G1 report")?);
    let output=PathBuf::from(args.next().context("new output directory")?);
    let depth:usize=args.next().context("depth")?.to_string_lossy().parse()?;
    let steps:usize=args.next().context("steps")?.to_string_lossy().parse()?;
    ensure!(args.next().is_none() && matches!(depth,2|512) && (1..=128).contains(&steps),"reference scope");
    ensure!(env::var("RK_NPU_ATTN_LUT_EXP").as_deref()==Ok("0") &&
            env::var("RK_NPU_ATTN_PIPELINE").as_deref()==Ok("0"),"explicit CPU attention environment");
    let report:Value=serde_json::from_slice(&fs::read(report_path)?)?;
    ensure!(report["depth"]==512 && report["token_source"]=="mt19937(seed) % vocab_size", "official cohort");
    let ids:Vec<u32>=serde_json::from_value(report["synthetic_token_ids"].clone())?;
    ensure!(ids.len()==640,"official token inventory");
    fs::create_dir(&output)?;
    let tune_cache=PathBuf::from(env::var_os("V812_TUNE_CACHE").context("frozen tune cache")?);
    ensure!(tune_cache.is_dir(),"V8-12 shadow needs frozen G1 cache");
    let device=std::ffi::CString::new(env::var("V812_ROCKET_DEVICE")?)?;
    ensure!(matches!(device.to_bytes(),b"/dev/accel/accel0"),"V8-12 fixed device path");
    let deadline:u64=env::var("V812_USEFUL_DEADLINE_NS")?.parse()?;
    let mut m=model::load(ModelOptions {
        path:model_path,context:4096,chunk:128,prefill_ubatches:1,threads:4,npu_mask:7,cpu_mask:0xf0,
        tune:true,tune_search:false,compress_w8a8:false,tune_cache,attention_tile:512,
        vision_dtype:Default::default(),checkpoints:open_rknpu2_lm_infer::model::CheckpointOptions{capacity:1,..Default::default()},experts:Default::default(),speculation:Default::default(),
    })?;
    ensure!(m.info().vocab_size==248320 && m.stats()["speculation_enabled"]==false,"wrong reference model");
    m.prepare(depth)?;
    let warmup_prefill=std::time::Instant::now();
    m.prefill(&ids[..depth])?;
    let warmup_prefill_ns=warmup_prefill.elapsed().as_nanos();
    let mode=env::var("V812_RUN_MODE")?;
    ensure!(matches!(mode.as_str(),"gate"|"timed") && depth==512 && steps==128,"integrated cohort required");
    let mut gate=if mode=="gate" {
        let g=gate::Gate::new(PathBuf::from(env::var_os("V812_REFERENCE").context("sealed reference")?),&ids)?;
        m.v812_dump_state(&output.join(format!("state-{depth}")))?;
        g.state(&output,depth)?;
        Some(g)
    } else {None};
    m.prepare(1)?;
    // G1 loads the CPU pool on CPUs 4–7; only the native submit caller is repinned.
    open_rknpu2_lm_infer::npu::v812_rocket_open(&device,deadline,mode=="timed")?;
    if mode=="timed" {
        m.v812_save_prefix()?;
        let oracle=gate::Gate::new(PathBuf::from(env::var_os("V812_REFERENCE").context("sealed reference")?),&ids)?;
        return gate::timed(m.as_mut(),&ids,setup,warmup_prefill_ns,&output,&oracle);
    }
    println!("V812_STAGE gate");
    let mut out=BufWriter::new(fs::File::create_new(output.join("logits.f32le"))?);
    let mut top=Vec::with_capacity(steps);
    for (step,&id) in ids[depth..depth+steps].iter().enumerate() {
        let check_order=step==0 && env::var("V812_CHECK_ORDER").as_deref()==Ok("1");
        if check_order { open_rknpu2_lm_infer::npu::v812_linear_binding::begin()?; }
        open_rknpu2_lm_infer::npu::v812_verify_partials(step==0);
        open_rknpu2_lm_infer::npu::v812_shadow_start()?;
        let row=m.forward(&[id])?;
        open_rknpu2_lm_infer::npu::v812_shadow_finish()?;
        if check_order { open_rknpu2_lm_infer::npu::v812_linear_binding::finish(&output.join("dispatch.csv"))?; }
        ensure!(row.len()==248320 && row.iter().all(|v|v.is_finite()),"invalid logits");
        let mut argmax=0;
        for (i,&value) in row.iter().enumerate() {
            out.write_all(&value.to_bits().to_le_bytes())?;
            if value>row[argmax] { argmax=i; }
        }
        top.push(argmax);
        out.flush()?;
        let g=gate.as_mut().context("no gate")?;
        g.logits(step,row,argmax)?;
        if step==0 || step+1==steps {
            let position=depth+step+1;
            m.v812_dump_state(&output.join(format!("state-{position}")))?;
            g.state(&output,position)?;
        }
        if (step+1)%8==0 { eprintln!("CPU_REFERENCE_COMPLETED {}",step+1); }
    }
    out.flush()?;
    ensure!(m.stats()["tune_cache_misses"]==0 && m.stats()["strategy_fallback_calls"]==0,
        "V8-12 shadow cache coverage");
    open_rknpu2_lm_infer::npu::v812_shadow_close()?;
    fs::write(output.join("reference.json"),serde_json::to_vec_pretty(&json!({
        "cohort":"official-g1-mt19937", "depth":depth,"input_ids":&ids[..depth+steps],"steps":steps,
        "vocab":m.info().vocab_size,"top1":top,"position":m.stats()["position"],"timed":false
    }))?)?;
    println!("V812_GATE_PASS 128");
    Ok(())
}
