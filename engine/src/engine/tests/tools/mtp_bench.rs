//! Real generation benchmark: includes complete draft/target/replay/head calls.
//! N4K: one user request, with no synthetic prompt or token padding.
//! Model, kernels, speculation and sampling implementations are unchanged.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use open_rknpu2_lm_infer::{
    engine::Prompt,
    model::{self, LanguageModel, ModelOptions},
    sampling::{DraftSampling, Sampler, SamplingParams},
    speculative,
    text::TextCodec,
    validation::BoardLock,
};
use serde_json::json;
use std::{path::PathBuf, sync::atomic::AtomicBool, time::Instant};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(
        long = "spec-draft-n-max",
        visible_alias = "draft",
        default_value_t = 0
    )]
    draft: usize,
    /// Ordered configurations, e.g. 0,1,1,0 for a paired ABBA block.
    #[arg(long, value_delimiter = ',')]
    schedule: Vec<usize>,
    #[arg(
        long = "spec-draft-p-min",
        visible_alias = "draft-p-min",
        default_value_t = 0.
    )]
    draft_p_min: f64,
    #[arg(long = "spec-draft-sampling", value_enum, default_value = "greedy")]
    draft_sampling: DraftSampling,
    /// Candidate count for confidence; zero uses the full vocabulary.
    #[arg(long, default_value_t = 10)]
    draft_confidence_top_k: usize,
    /// Threshold per ordered configuration; defaults to --draft-p-min.
    #[arg(long, value_delimiter = ',')]
    p_min_schedule: Vec<f64>,
    #[arg(long)]
    draft_keep_low_confidence: bool,
    #[arg(long, value_delimiter = ',')]
    keep_low_confidence_schedule: Vec<bool>,
    #[arg(long)]
    trace_draft_confidence: bool,
    #[arg(long, default_value_t = 64)]
    steps: usize,
    #[arg(long, default_value_t = 1)]
    samples: usize,
    #[arg(long, default_value_t = 1)]
    warmup: usize,
    #[arg(long, default_value_t = 128)]
    chunk: usize,
    #[arg(long, default_value_t = 1024)]
    context: usize,
    #[arg(long)]
    tune_cache: Option<PathBuf>,
    #[arg(long)]
    prompts: Option<PathBuf>,
    /// A UTF-8 prompt file, passed verbatim as the user message.
    #[arg(long, conflicts_with_all = ["prompts", "token_windows"])]
    prompt_file: Option<PathBuf>,
    /// Pretokenized independent windows, no chat template or added special tokens.
    #[arg(long, conflicts_with = "prompts")]
    token_windows: Option<PathBuf>,
    #[arg(long, default_value_t = open_rknpu2_lm_infer::sampling::DEFAULT_TEMPERATURE)]
    temperature: f32,
    #[arg(long, default_value_t = 42)]
    seed: u64,
}
// opens, B allocations, upload bytes, hits, B frees, closes, live and peak B.
fn fp16_stats() -> [u64;8] {
    unsafe extern "C" { fn rk_npu_n4i_snapshot(out: *mut u64); }
    let mut a=[0;8];
    unsafe { rk_npu_n4i_snapshot(a.as_mut_ptr()); }
    a
}
fn rss_high_water_kib() -> Result<u64> {
    let s=std::fs::read_to_string("/proc/self/status")?;
    Ok(s.lines().find(|l| l.starts_with("VmHWM:")).context("VmHWM missing")?
        .split_whitespace().nth(1).context("VmHWM value missing")?.parse()?)
}
fn resident_mode() -> bool { std::env::var("N4I_FP16").as_deref()==Ok("B") }
// Confirm a continuation entirely from the already-visible ID history.
// Longest match first, leftmost match on ties (Transformers defaults).
unsafe extern "C" {fn rk_npu_r05_views(out:*mut u64); fn r05_gqa_stats(out:*mut u64); fn r05_gqa_qual(active:i32);}
fn counts()->([u64;6],[u64;3],[u64;8]){
    let mut views=[0;3];let mut gqa=[0;8];unsafe{rk_npu_r05_views(views.as_mut_ptr());r05_gqa_stats(gqa.as_mut_ptr());}
    (open_rknpu2_lm_infer::npu::r05_resident(),views,gqa)
}
fn final_views()->[u64;3]{
    unsafe extern "C" {fn r05_final_stats(p:*mut u64);}
    let mut row=[0;3];unsafe{r05_final_stats(row.as_mut_ptr())};row
}
// Prefill-only phase budget: the five model stage timers plus the bridge
// copy-out counter. Reads only, no effect on compute or logits.
fn phase_snapshot(m: &dyn LanguageModel) -> [Option<f64>;5] {
    let stats = m.stats();
    let mut p = [None;5];
    for (i,key) in ["linear_ms","attention_ms","gdn_ms","cpu_ms","head_ms"].iter().enumerate() {
        p[i] = stats[*key].as_f64();
    }
    p
}
fn copy_counts() -> [u64;2] {
    unsafe extern "C" { fn rk_npu_r05_copy(out: *mut u64); }
    let mut c=[0;2]; unsafe { rk_npu_r05_copy(c.as_mut_ptr()); }
    c
}
// W4 disgiunto in prefill: input, submit, wait, output, recheck (ns) e contatore launch.
// Sola lettura dei contatori del bridge, nessun effetto su compute o logits.
fn w4_host() -> [f64;7] {
    unsafe extern "C" { fn r05_w4_host(out: *mut f64); }
    let mut c=[0.;7]; unsafe { r05_w4_host(c.as_mut_ptr()); }
    c
}
fn w4_times() -> [u64;6] {
    unsafe extern "C" { fn rk_npu_w4_times(out: *mut u64); }
    let mut c=[0;6]; unsafe { rk_npu_w4_times(c.as_mut_ptr()); }
    c
}
fn lookup(history:&[u32],remaining:usize,cap:usize,eos:&[u32])->Vec<u32> {
    let count=cap.min(10).min(remaining.saturating_sub(1));
    if count==0 || history.len()<2{return Vec::new();}
    for width in (1..=2.min(history.len()-1)).rev() {
        let suffix=&history[history.len()-width..];
        if let Some(start)=history[..history.len()-1].windows(width).position(|row|row==suffix) {
            let from=start+width;
            return history[from..(from+count).min(history.len())].iter().copied()
                          .take_while(|tok|!eos.contains(tok)).collect();
        }
    }
    Vec::new()
}

fn lookup_round(m:&mut dyn LanguageModel,sampler:&mut Sampler,anchor:u32,draft:&[u32],
                cancel:&AtomicBool)->Result<speculative::VerifiedRound>{
    ensure!(sampler.greedy(),"prompt lookup diagnostic requires greedy sampling");
    let mut inputs=Vec::with_capacity(draft.len()+1);
    inputs.push(anchor);
    inputs.extend_from_slice(draft);
    let result=(||->Result<_>{
        let vocab=m.info().vocab_size;
        let logits=m.verify_tokens(&inputs,cancel)?.to_vec();
        ensure!(logits.len()==inputs.len()*vocab,"lookup target logits size");
        let mut history=sampler.clone();
        let mut output=Vec::with_capacity(inputs.len());
        let mut accepted=0;
        for (row,values) in logits.chunks_exact(vocab).enumerate() {
            let token=sampler.sample_via(&mut history,values)?;
            output.push(token);
            if draft.get(row)!=Some(&token){break;}
            accepted+=1;
            history.observe(token);
        }
        Ok(speculative::VerifiedRound{inputs,output,logits,accepted,draft_ms:0.,verify_ms:0.,
            draft_attempts:0,draft_confidence:Vec::new(),confidence_stopped:false})
    })();
    if result.is_err(){m.abort_verification()?;}
    result
}

fn generate(
    m: &mut dyn LanguageModel,
    tokens: &[u32],
    steps: usize,
    params: SamplingParams,
    draft_options: speculative::DraftOptions,
    expected: Option<&[u32]>,
    failure: &std::path::Path,
    user_prompt: bool,
) -> Result<serde_json::Value> {
    let mut eos = m.info().eos_tokens.clone();
    eos.sort_unstable();
    eos.dedup();
    let lookup_cap=std::env::var("R05_PROMPT_LOOKUP").unwrap_or_else(|_|"0".to_string()).parse::<usize>()?;
    ensure!([0,1,3].contains(&lookup_cap) && (lookup_cap==0 || m.speculation_window()==0),"lookup requires the target-only model");
    let mut history=if lookup_cap>0 {tokens.to_vec()} else {Vec::new()};
    let mut committed = Vec::with_capacity(steps);
    let mut emitted = Vec::with_capacity(steps);
    let (mut proposed, mut accepted_verified, mut accepted_committed, mut accepted_emitted,
        mut rejected, mut replay_rows, mut replay_rejection_rounds, mut replay_eos_rounds) =
        (0usize,0usize,0usize,0usize,0usize,0usize,0usize,0usize);
    let mut target_dump = std::env::var_os("R03_MTP_LOGITS").map(|path| -> Result<_> {
        use std::fs::OpenOptions;
        static FIRST:std::sync::atomic::AtomicBool=std::sync::atomic::AtomicBool::new(true);
        if FIRST.swap(false,std::sync::atomic::Ordering::Relaxed) {
            Ok(Some(std::io::BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?)))
        } else { Ok(None) }
    }).transpose()?.flatten();
    // Check end of prefill before first-token publication starts decode timing.
    let fp16_entry = fp16_stats();
    let rss_entry = if std::env::var_os("N4I_DECODE").is_some() {
        let vm = rss_high_water_kib()?;
        let cap: u64 = std::env::var("N4I_RSS_CAP_KIB")?.parse()?;
        ensure!(vm<=cap,"N4I measured request exceeds RSS budget");
        Some(vm)
    } else { None };
    let profile = open_rknpu2_lm_infer::npu::n4j_profile();
    let profile_start = profile.then(|| m.stats());
    if profile {open_rknpu2_lm_infer::npu::n4j_phases(true);}
    let before=counts();
    let last_before=final_views();
    let start = Instant::now();
    m.reset()?;
    m.reserve(tokens.len() + steps)?;
    // A native W4 plan is qualified only for M=128 and M=1 (M=2 is verification).
    // Feed the residual through real M1 forwards; never append tokens to the prompt.
    let full = tokens.len() / 128 * 128;
    m.prepare(if user_prompt { full.max(1) } else { tokens.len() })?;
    let mut sampler = Sampler::new(params, m.info().vocab_size, tokens)?;
    let cancel = AtomicBool::new(false);
    // Prefill-only budget: snapshot the stage timers and bridge counters right
    // before the prefill forward so the delta covers exactly the M128 chunks.
    let snap0=m.stats(); let cpu_scope0=snap0["cpu_scopes"].clone();
    let gdn0:Vec<_>=["gdn_conv_ms","gdn_split_norm_ms","gdn_core_ms","gdn_output_norm_ms","gdn_layer_prepare_ms","gdn_gates_ms","gdn_buffers_ms"].iter().map(|k|snap0[*k].clone()).collect();
    let pf_phase0 = phase_snapshot(m);
    let pf_copy0 = copy_counts();
    let pf_cnt0 = counts();
    let pf_fin0 = final_views();
    let pf_w40 = w4_times();
    let host0=w4_host();
    let forward_start=Instant::now();
    let logits = if user_prompt && full < tokens.len() {
        if full != 0 { m.prefill(&tokens[..full])?; }
        // The native M1 scope includes the output head. Consume that projection
        // for its plan contract but do not sample or publish intermediate logits.
        for token in &tokens[full..tokens.len()-1] { m.forward(std::slice::from_ref(token))?; }
        m.forward(&tokens[tokens.len()-1..])?
    } else { m.forward(tokens)? };
    let forward_ns=forward_start.elapsed().as_nanos() as u64;
    let first_id = sampler.sample(logits)?;
    if let Some(writer)=target_dump.as_mut() {
        use std::io::Write;
        let bytes=unsafe {std::slice::from_raw_parts(logits.as_ptr() as *const u8,4*logits.len())};
        writer.write_all(bytes)?;
    }
    // Prefill phase budget: snapshot once the prefill logits are consumed, so the
    // stage-timer/counter delta covers exactly the forward. None marks a stage the
    // model does not expose. Validated here, before the decode timer starts.
    let snap1=m.stats(); let cpu_scope1=snap1["cpu_scopes"].clone();
    let gdn1:Vec<_>=["gdn_conv_ms","gdn_split_norm_ms","gdn_core_ms","gdn_output_norm_ms","gdn_layer_prepare_ms","gdn_gates_ms","gdn_buffers_ms"].iter().map(|k|snap1[*k].clone()).collect();
    let pf_phase1 = phase_snapshot(m);
    let pf_copy1 = copy_counts();
    let pf_cnt1 = counts();
    let pf_fin1 = final_views();
    let pf_w41 = w4_times();
    let host1=w4_host();
    let host:Vec<f64>=(0..7).map(|i|host1[i]-host0[i]).collect();
    let pf_stage_keys = ["linear_ms","attention_ms","gdn_ms","cpu_ms","head_ms"];
    let pf_phase_ms: Vec<Option<f64>> = (0..5).map(|i| match (pf_phase0[i], pf_phase1[i]) {
        (Some(a), Some(b)) => Some(b - a), _ => None }).collect();
    let pf_copy_ns_calls = [pf_copy1[0].saturating_sub(pf_copy0[0]), pf_copy1[1].saturating_sub(pf_copy0[1])];
    let pf_w8: Vec<u64> = (0..6).map(|i| pf_cnt1.0[i].saturating_sub(pf_cnt0.0[i])).collect();
    let pf_views: Vec<u64> = (0..3).map(|i| pf_cnt1.1[i].saturating_sub(pf_cnt0.1[i])).collect();
    let pf_gqa: Vec<u64> = (0..8).map(|i| pf_cnt1.2[i].saturating_sub(pf_cnt0.2[i])).collect();
    let pf_final: Vec<u64> = (0..3).map(|i| pf_fin1[i].saturating_sub(pf_fin0[i])).collect();
    let pf_w4: Vec<u64> = (0..6).map(|i| pf_w41[i].saturating_sub(pf_w40[i])).collect();
    let fwd_ms = forward_ns as f64 / 1e6;
    for (i, opt) in pf_phase_ms.iter().enumerate() {
        if let Some(v) = opt {
            ensure!(v.is_finite() && *v >= 0.0 && *v <= fwd_ms + 1000.0,
                "prefill stage {} out of range: {} ms (forward {} ms)", pf_stage_keys[i], v, fwd_ms);
        }
    }
    ensure!(pf_phase_ms.iter().any(|v| v.is_some()), "prefill exposed no stage timer");
    let mut round_trace=Vec::new();
    let mut first = None;
    let mut last = None;
    let mut publish = |id, emitted: &mut Vec<u32>| {
        emitted.push(id);
        let now = Instant::now();
        if first.is_none() { first = Some(now); }
        last = Some(now);
    };
    let check = |at: usize, id: u32| expected.is_none_or(|ids| ids.get(at) == Some(&id));
    let fail = |m: &dyn LanguageModel, at: usize, id: Option<u32>, prefix: &[u32], inputs: &[u32], selected: &[u32], consumed: usize| -> Result<()> {
        let state = failure.with_extension("state.json");
        let state_error = m.v812_dump_state(&state).err().map(|e| format!("{e:#}"));
        std::fs::write(failure, serde_json::to_vec_pretty(&json!({"first_index_zero": at,
            "off":expected.and_then(|ids| ids.get(at)),"actual":id,"position":m.position(),
            "matched_prefix":prefix,"inputs":inputs,"selected":selected,"committed_rows":consumed,
            "state_error":state_error}))?)?;
        anyhow::bail!("N4G first greedy mismatch at output index {at}");
    };
    if !check(0, first_id) { fail(m, 0, Some(first_id), &committed, &[], &[first_id], 0)?; }
    committed.push(first_id);
    if lookup_cap>0{history.push(first_id);}
    sampler.observe(first_id);
    if !eos.contains(&first_id) { publish(first_id, &mut emitted); }
    while committed.len() < steps && !eos.contains(committed.last().unwrap()) {
        let anchor = *committed.last().unwrap();
        if lookup_cap>0 || m.speculation_window() > 0 {
            let remaining=steps-committed.len();
            let r=if lookup_cap>0 {
                let draft=lookup(&history,remaining,lookup_cap,&eos);
                lookup_round(m,&mut sampler,anchor,&draft,&cancel)?
            } else {
                speculative::run_round_with_options(m,&mut sampler,anchor,remaining,&cancel,draft_options)?
            };
            let take = r.output.iter().position(|id| eos.contains(id)).map_or(r.output.len(), |i|i+1);
            for (i,&id) in r.output[..take].iter().enumerate() {
                if !check(committed.len()+i, id) {
                    m.finish_verification(i+1)?;
                    fail(m, committed.len()+i, Some(id), &committed, &r.inputs, &r.output, i+1)?;
                }
            }
            if let Some(writer)=target_dump.as_mut() {
                use std::io::Write;
                let width=m.info().vocab_size;
                for logits in r.logits[..take*width].chunks_exact(width) {
                    let bytes=unsafe {std::slice::from_raw_parts(logits.as_ptr() as *const u8,4*width)};
                    writer.write_all(bytes)?;
                }
            }
            round_trace.push((r.inputs.len(),r.accepted,take));
            m.finish_verification(take)?;
            let p = r.inputs.len()-1;
            let rej = p-r.accepted;
            let clipped = usize::from(eos.contains(&r.output[take-1]));
            proposed += p;
            accepted_verified += r.accepted;
            accepted_committed += r.accepted.min(take);
            accepted_emitted += r.accepted.min(take-clipped);
            rejected += rej;
            if take < r.inputs.len() {
                replay_rows += take;
                if rej > 0 { replay_rejection_rounds += 1; } else { replay_eos_rounds += 1; }
            }
            for &id in &r.output[..take] {
                if lookup_cap>0{history.push(id);}
                sampler.observe(id);
                committed.push(id);
                if !eos.contains(&id) { publish(id, &mut emitted); }
            }
        } else {
            let id = sampler.sample(m.forward(&[anchor])?)?;
            if !check(committed.len(), id) { fail(m, committed.len(), Some(id), &committed, &[anchor], &[id], 1)?; }
            sampler.observe(id);
            committed.push(id);
            if !eos.contains(&id) { publish(id, &mut emitted); }
        }
    }
    let done = Instant::now();
    let last_after=final_views();
    let after=counts();
    if let Some(mut writer)=target_dump {use std::io::Write;writer.flush()?;}
    let fp16_exit = fp16_stats();
    let rss_exit = if rss_entry.is_some() { Some(rss_high_water_kib()?) } else { None };
    if expected.is_some_and(|ids| ids.len() != committed.len()) {
        fail(m, committed.len(), None, &committed, &[], &[], 0)?;
    }
    ensure!(m.position() == tokens.len() + committed.len()-1,"pending-anchor position mismatch");
    let profile_end = profile.then(|| m.stats());
    let phase_ns = profile.then(|| open_rknpu2_lm_infer::npu::n4j_phases(false));
    Ok(json!({"prefill_ns":forward_ns,"prefill_budget":{"gdn_edges":[gdn0,gdn1],"cpu_scope_edges":[cpu_scope0,cpu_scope1],"stage_keys":pf_stage_keys,"stage_ms":pf_phase_ms,"copy_ns_calls":pf_copy_ns_calls,"w8_resident":pf_w8,"views":pf_views,"final_views_bytes_calls_checks":pf_final,"gqa":pf_gqa,"w4_host":{"scan_us":host[0],"pack_us":host[1],"sync_us":host[2],"reduce_us":host[3],"worker_submit_us":host[4],"wall_us":host[5],"calls":host[6]},"w4_prefill":{"input_ns":pf_w4[0],"submit_ns":pf_w4[1],"wait_ns":pf_w4[2],"output_ns":pf_w4[3],"recheck_ns":pf_w4[4],"launches":pf_w4[5]}},"w8":(0..6).map(|i|after.0[i]-before.0[i]).collect::<Vec<_>>(),
         "views":(0..3).map(|i|after.1[i]-before.1[i]).collect::<Vec<_>>(),
         "final_views_bytes_calls_checks":(0..3).map(|i|last_after[i]-last_before[i]).collect::<Vec<_>>(),
         "gqa":(0..8).map(|i|after.2[i]-before.2[i]).collect::<Vec<_>>(),"round_trace":round_trace,"n4j_phases":phase_ns,"n4j_stats_start":profile_start,"n4j_stats_end":profile_end,"fp16_edges":[fp16_entry,fp16_exit],"rss_hwm_kib_edges":[rss_entry,rss_exit],"committed_ids":committed,"emitted_ids":emitted,"emitted_in_decode":emitted.len().saturating_sub(1),
        "budget_after_first":steps-1,"eos_ids":eos,"eos_policy":"stop_before_emit","forced_candidate":false,"prompt_lookup_cap":lookup_cap,
        "ttft_ns":first.map_or(0, |t|(t-start).as_nanos() as u64),
        "request_to_last_emit_ns":last.map_or(0, |t|(t-start).as_nanos() as u64),
        "request_complete_ns":(done-start).as_nanos() as u64,
        "decode_ns":first.map_or(0, |t|(done-t).as_nanos() as u64),
        "counters":{"proposed":proposed,"accepted_verified":accepted_verified,"accepted_committed":accepted_committed,
        "accepted_emitted":accepted_emitted,"rejected":rejected,"replay_rounds":replay_rejection_rounds+replay_eos_rounds,
        "replay_rows":replay_rows,"replay_rejection_rounds":replay_rejection_rounds,"replay_eos_rounds":replay_eos_rounds}}))
}
fn main() -> Result<()> {
    let lookup_enabled=std::env::var("R05_PROMPT_LOOKUP").is_ok_and(|v|v!="0");
    ensure!(!lookup_enabled || std::env::var_os("N4G_EXPECT").is_none(),"lookup cannot receive target reference IDs");
    let expected: Option<Vec<u32>> = std::env::var_os("N4G_EXPECT").map(|p| -> Result<_> { Ok(serde_json::from_slice(&std::fs::read(p)?)?) }).transpose()?;
    let args = Args::parse();
    ensure!(args.steps >= 2 && args.steps <= 129 && args.samples == 1 && args.warmup <= 1 &&
        args.temperature == 0. && args.seed == 42 && args.draft <= 2 && args.schedule.is_empty() &&
        args.draft_sampling == DraftSampling::Greedy && !args.trace_draft_confidence && args.draft_p_min == 0., "N4G fast frontend recipe");
    let user_prompt = args.prompt_file.is_some();
    ensure!(!user_prompt || expected.is_none(), "N4K cannot use fixed expected IDs");
    let prompts: Vec<String> = if let Some(path) = &args.prompt_file {
        let bytes = std::fs::read(path)?;
        ensure!(bytes.len() <= 65536, "prompt byte limit");
        let text = String::from_utf8(bytes)?;
        ensure!(!text.trim().is_empty(), "empty prompt");
        vec![text]
    } else if let Some(path) = &args.prompts {
        serde_json::from_slice(&std::fs::read(path)?)?
    } else {
        vec![
            "Explain the differences between TCP and UDP, with practical examples.".into(),
            "请详细解释归并排序的原理，并给出 Python 实现。".into(),
        ]
    };
    let codec = TextCodec::load(&args.model)?;
    let encoded: Vec<Vec<u32>> = if let Some(path) = &args.token_windows {
        let windows: Vec<Vec<u32>> = serde_json::from_slice(&std::fs::read(path)?)?;
        ensure!(!windows.is_empty() && windows.iter().all(|w| !w.is_empty()
            && w.len() + args.steps <= args.context), "invalid G1 token windows");
        windows
    } else { prompts
        .iter()
        .map(|text| {
            codec.encode(&Prompt::Chat {
                messages: vec![json!({"role":"user","content":text})],
                tools: None,
                enable_thinking: false,
            })
        })
        .collect::<Result<_>>()? };
    if user_prompt {
        ensure!(encoded.len() == 1 && !encoded[0].is_empty()
                && encoded[0].len() <= 512 && encoded[0].len() + args.steps <= args.context,
                "N4K admits at most 512 encoded chat tokens");
    }
    let _lock = BoardLock::acquire()?;
    let schedule = if args.schedule.is_empty() {
        vec![args.draft]
    } else {
        args.schedule.clone()
    };
    ensure!(schedule.iter().all(|&k| k <= 7), "draft length exceeds 7");
    let p_min_schedule = if args.p_min_schedule.is_empty() {
        vec![args.draft_p_min; schedule.len()]
    } else {
        args.p_min_schedule.clone()
    };
    ensure!(
        p_min_schedule.len() == schedule.len()
            && p_min_schedule
                .iter()
                .all(|p| p.is_finite() && (0. ..=1.).contains(p)),
        "provide one p_min in [0,1] per configuration"
    );
    let keep_schedule = if args.keep_low_confidence_schedule.is_empty() {
        vec![args.draft_keep_low_confidence; schedule.len()]
    } else {
        args.keep_low_confidence_schedule.clone()
    };
    ensure!(
        keep_schedule.len() == schedule.len(),
        "provide one keep policy per configuration"
    );
    let native = open_rknpu2_lm_infer::npu::n4g_rocket();
    let offline = std::env::var("N4G_TARGET_FIXTURE").as_deref() == Ok("1");
    ensure!(!offline || native, "N4G fixture needs the X frontend");
    if native {
        ensure!(args.chunk==128 && args.context==4096 && args.seed==42 && args.temperature==0.
                && schedule.iter().all(|&k| k<=2) && (user_prompt || encoded.iter().all(|p| p.len()%128==0))
                && args.tune_cache.is_some()
                && std::env::var("RK_NPU_S02_BACKEND").as_deref()==Ok("adapter")
                && std::env::var("V10_PREFILL_ROCKET").as_deref()==Ok("1")
                && std::env::var("V10_N2_MASTER").as_deref()==Ok("1"), "N4G guarded X parameters");
        use open_rknpu2_lm_infer::npu;
        if offline {
            ensure!(std::env::var_os("ROCK_USEFUL_DEADLINE_NS").is_none() && !std::path::Path::new("/dev/accel/accel0").exists(), "N4G fixture requires no device");
            npu::v812_shadow_open()?;
        } else {
            let deadline = std::env::var("ROCK_USEFUL_DEADLINE_NS")?.parse()?;
            std::fs::File::open("/dev/accel/accel0")?;
            npu::v812_rocket_open(c"/dev/accel/accel0",deadline,true)?;
        }
        npu::v812_verify_partials(offline);
        npu::v9_set_rocket_gqa(false);
    }
    let mut m = model::load(ModelOptions {
        path: args.model,
        context: args.context,
        chunk: args.chunk,
        prefill_ubatches: 1,
        threads: 4,
        npu_mask: 7,
        cpu_mask: 0xf0,
        tune: args.tune_cache.is_some(),
        tune_search: false,
        compress_w8a8: false,
        tune_cache: args.tune_cache.unwrap_or_default(),
        attention_tile: 512,
        vision_dtype: Default::default(),
        checkpoints: Default::default(),

        experts: Default::default(),

        speculation: open_rknpu2_lm_infer::model::SpeculativeConfig {
            kind: open_rknpu2_lm_infer::model::SpeculativeType::DraftMtp,
            max_draft: schedule[0],
            p_min: 0.,
            sampling: Default::default(),
            ..Default::default()
        },
    })?;
    let params = SamplingParams {
        temperature: args.temperature,
        seed: Some(args.seed),
        ..Default::default()
    };
    ensure!(encoded.len() == 1, "N4G one request fixture");
    let opts = speculative::DraftOptions { sampling: DraftSampling::Greedy, ..Default::default() };
    let failure = args.output.with_extension("mismatch.json");
    let tokens = &encoded[0];
    use open_rknpu2_lm_infer::npu;
    let device = native && !offline;
    ensure!(!device || args.warmup == 1, "physical N4G requires one same-process qualification request");
    if !device && std::env::var("R05_GQA_CPU_EXACT").as_deref()==Ok("1"){unsafe{r05_gqa_qual(1);}}
    let start_edge = device.then(npu::n4g_phase_snapshot);
    let mut warmup = None;
    if args.warmup == 1 {
        npu::n4g_set_qualification(device);
        npu::r05_resident_qualify(device);unsafe{r05_gqa_qual(1);}
        let result = generate(m.as_mut(), tokens, args.steps, params.clone(), opts, expected.as_deref(), &failure, user_prompt);
        npu::n4g_set_qualification(false);
        npu::r05_resident_qualify(false);unsafe{r05_gqa_qual(0);}
        warmup = Some(result?);
    }
    let qualified_edge = device.then(npu::n4g_phase_snapshot);
    let qualified_fp16=fp16_stats();
    let decode=std::env::var_os("N4I_DECODE").is_some();
    if decode {
        ensure!(device && warmup.is_some(), "N4J requires native qual before timer");
    }
    if decode && args.draft>0 && (!user_prompt || qualified_fp16[0] != 0) {
        if resident_mode() {
            ensure!(qualified_fp16[0]==1 && qualified_fp16[1]>0 && qualified_fp16[3]>0 &&
                    qualified_fp16[4]==0 && qualified_fp16[5]==0 && qualified_fp16[6]>0 &&
                    qualified_fp16[7]<=256<<20, "N4I B not resident after warmup");
        } else {
            ensure!(qualified_fp16[0]>0 && qualified_fp16[0]==qualified_fp16[1] && qualified_fp16[3]==0 &&
                    qualified_fp16[1]==qualified_fp16[4] && qualified_fp16[0]==qualified_fp16[5] &&
                    qualified_fp16[6]==0, "N4I A is not transient after warmup");
        }
    }
    if decode {eprintln!("N4I_QUALIFIED");}
    let local_ids: Option<Vec<u32>> = warmup.as_ref().filter(|_|!lookup_enabled).map(|w| serde_json::from_value(w["committed_ids"].clone())).transpose()?;
    let census = std::env::var("N4N_PROFILE").as_deref()==Ok("1");
    if census { npu::n4n_enable(); npu::n4m_set_profile(true); }
    let mut sample = match generate(m.as_mut(), tokens, args.steps, params, opts, expected.as_deref().or(local_ids.as_deref()), &failure, user_prompt) {
        Err(err) if std::env::var_os("N4G_FC_ONLY").is_some() &&
            err.chain().any(|e| e.to_string() == "N4I end isolated mtp.fc gate") => return Ok(()),
        result => result?,
    };
    if census { npu::n4m_set_profile(false); npu::n4n_finish(); }
    let final_edge = device.then(npu::n4g_phase_snapshot);
    if let (Some(a), Some(b)) = (qualified_edge, final_edge) {
        ensure!(a[0] > 0 && a[..2] == b[..2], "resident target plan set changed across request reset");
    }
    if user_prompt {
        let emitted: Vec<u32> = serde_json::from_value(sample["emitted_ids"].clone())?;
        sample["text"] = codec.decode(&emitted, true)?.into();
        sample["prefill_m128_blocks"] = (tokens.len() / 128).into();
        sample["prefill_m1_rows"] = (tokens.len() % 128).into();
    }
    sample["draft"] = args.draft.into();
    sample["prompt"] = json!(tokens);
    sample["temperature"] = args.temperature.into();
    sample["seed"] = args.seed.into();
    sample["probes"] = npu::n4j_profile().into();
    sample["warmup"] = args.warmup.into();
    let final_fp16=fp16_stats();
    if decode && args.draft>0 && resident_mode() && (!user_prompt || final_fp16[0] != 0) {
        let entry: [u64;8]=serde_json::from_value(sample["fp16_edges"][0].clone())?;
        for k in [0,1,2,4,5,6,7] {
            ensure!(qualified_fp16[k]==entry[k] && entry[k]==final_fp16[k], "N4I B cache changed after warmup: counter {k}");
        }
        ensure!(entry[3]>qualified_fp16[3] && final_fp16[3]>entry[3], "N4I B expected prefill and decode hits");
    }
    if native {
        drop(m);
        open_rknpu2_lm_infer::npu::v812_shadow_close()?;
    }
    let freed=fp16_stats();
    if decode {
        ensure!(freed[1]==freed[4] && freed[0]==freed[5] && freed[6]==0,"N4I unreleased native FP16 state");
    }
    std::fs::write(&args.output, serde_json::to_vec_pretty(&json!({"samples":[sample],"untimed_warmup":warmup,
        "rocket_phase_edges":[start_edge,qualified_edge,final_edge],"fp16_request_edges":[qualified_fp16,final_fp16,freed]}))?)?;
    Ok(())
}
