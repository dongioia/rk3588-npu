use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::{fs,io::Read,path::{Path,PathBuf},time::Instant};

const MAX_NRMSE:f64=0.001;
const MAX_REL_PEAK:f64=0.005;

pub struct Gate {
    dir:PathBuf,
    top:Vec<usize>,
    shard:Option<fs::File>,
    bytes:Vec<u8>,
}
impl Gate {
    pub fn new(dir:PathBuf,ids:&[u32])->Result<Self> {
        let meta:Value=serde_json::from_slice(&fs::read(dir.join("reference.json"))?)?;
        ensure!(meta["cohort"]=="official-g1-mt19937" && meta["depth"]==512 && meta["position"]==640
            && meta["steps"]==128 && meta["vocab"]==248320 && meta["timed"]==false
            && serde_json::from_value::<Vec<u32>>(meta["input_ids"].clone())?==ids,"V8-12 oracle identity");
        let top:Vec<usize>=serde_json::from_value(meta["top1"].clone())?;
        ensure!(top.len()==128,"V8-12 oracle top1 count");
        Ok(Self{dir,top,shard:None,bytes:vec![0;248320*4]})
    }
    pub fn logits(&mut self,step:usize,row:&[f32],top:usize)->Result<()> {
        if step%16==0 { self.shard=Some(fs::File::open(self.dir.join(format!("ref-logits-{}.bin",step/16)))?); }
        self.shard.as_mut().context("no oracle shard")?.read_exact(&mut self.bytes)?;
        let label=format!("logits@{}",513+step);
        let delta=compare(&label, self.bytes.chunks_exact(4).map(|x|f32::from_le_bytes(x.try_into().unwrap())), row.iter().copied());
        ensure!(top==self.top[step],"V8-12 {label} top1 reference {} candidate {top}",self.top[step]);
        delta
    }
    pub fn state(&self,output:&Path,p:usize)->Result<()> {
        for (layers,kinds,typ) in [([0,30],["conv","gdn"],"f32"),([3,31],["key","value"],"f16")] {
            for layer in layers { for kind in kinds {
                let file=format!("l{layer}-{kind}.{typ}le");
                let reference=fs::read(self.dir.join(format!("ref-{p}-{file}")))?;
                let actual=fs::read(output.join(format!("state-{p}")).join(&file))?;
                let label=format!("{file}@{p}");
                ensure!(reference.len()==actual.len() && !actual.is_empty(),"V8-12 shape {label}");
                if p==512 {
                    ensure!(reference==actual,"V8-12 prefix not bit-identical {label}");
                } else if typ=="f32" {
                    let floats=|raw:&[u8]|->Vec<f32>{raw.chunks_exact(4).map(|x|f32::from_le_bytes(x.try_into().unwrap())).collect()};
                    compare(&label,floats(&reference).into_iter(),floats(&actual).into_iter())?;
                } else {
                    let floats=|raw:&[u8]|->Vec<f32>{raw.chunks_exact(2).map(|x|half::f16::from_bits(u16::from_le_bytes(x.try_into().unwrap())).to_f32()).collect()};
                    compare(&label,floats(&reference).into_iter(),floats(&actual).into_iter())?;
                }
            }}
        }
        Ok(())
    }
}
fn compare(label:&str,reference:impl Iterator<Item=f32>,candidate:impl Iterator<Item=f32>)->Result<()> {
    let (mut energy,mut residual,mut peak,mut max,mut worst)=(0f64,0f64,0f64,0f64,0usize);
    for (i,(u,v)) in reference.zip(candidate).enumerate() {
        ensure!(u.is_finite() && v.is_finite(),"V8-12 {label} nonfinite at {i}");
        let (u,v)=(f64::from(u),f64::from(v));
        let e=(u-v).abs();
        if e>max {max=e;worst=i;}
        peak=peak.max(u.abs());energy+=u*u;residual+=e*e;
    }
    let nrmse=if energy==0. && residual==0. {0.} else {(residual/energy).sqrt()};
    println!("V812_NUMERIC tensor={label} max_abs={max} ref_peak={peak} index={worst} nrmse={nrmse}");
    ensure!(max<=MAX_REL_PEAK*peak && nrmse<=MAX_NRMSE,"V8-12 first numeric mismatch {label} index {worst}");
    Ok(())
}

pub fn cpu_ns()->Result<u128> {
    let mut t=libc::timespec{tv_sec:0,tv_nsec:0};
    ensure!(unsafe{libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID,&mut t)}==0,"process CPU clock");
    Ok(t.tv_sec as u128*1_000_000_000+t.tv_nsec as u128)
}

pub fn timed(m:&mut dyn open_rknpu2_lm_infer::model::LanguageModel,ids:&[u32],setup:Instant,warmup_prefill_ns:u128,output:&Path,oracle:&Gate)->Result<()> {
    use open_rknpu2_lm_infer::npu;
    let setup_ns=setup.elapsed().as_nanos()-warmup_prefill_ns;
    println!("V812_STAGE warmup");
    let warmup=Instant::now();
    for (i,&token) in ids[512..].iter().enumerate() {
        npu::v812_verify_partials(i==0);
        npu::v812_shadow_start()?;
        m.forward(&[token])?;
        npu::v812_shadow_finish()?;
    }
    let warmup_decode_ns=warmup.elapsed().as_nanos();
    let reset=Instant::now();
    ensure!(m.restore_prefix(512)?==512 && m.position()==512,"restore exact 512-token checkpoint");
    let restore_prefix_ns=reset.elapsed().as_nanos();
    m.v812_dump_state(&output.join("state-512"))?;
    oracle.state(output,512)?;
    let prefill_ns=warmup_prefill_ns;
    m.prepare(1)?;
    let before=m.stats();
    npu::v812_verify_partials(false);
    println!("V812_STAGE timed");
    let mut cumulative=Vec::with_capacity(128);
    let poll=npu::v812_poll_wall_ns();
    let cpu=cpu_ns()?;
    let wall=Instant::now();
    for &token in &ids[512..] {
        npu::v812_shadow_start()?;
        m.forward(&[token])?;
        npu::v812_shadow_finish()?;
        cumulative.push(wall.elapsed().as_nanos());
    }
    let cpu_ns=cpu_ns()?-cpu;
    let ppoll_wall_ns=npu::v812_poll_wall_ns()-poll;
    let after=m.stats();
    let delta=|key:&str| -> Result<f64> {
        let value=after[key].as_f64().context(format!("missing ending {key}"))?-before[key].as_f64().context(format!("missing starting {key}"))?;
        ensure!(value.is_finite() && value>=0.,"negative stage delta {key}"); Ok(value)
    };
    let linear=delta("linear_ms")?+delta("head_ms")?;
    let attention=delta("attention_ms")?;
    let gdn=delta("gdn_ms")?;
    let total=*cumulative.last().context("no timed decode")? as f64/1e6;
    let other=total-linear-attention-gdn;
    ensure!(other>=0. && after["position"]==640 && after["tune_cache_misses"]==0
        && after["strategy_fallback_calls"]==0,"V8-12 timing coverage");
    fs::write(output.join("timing.json"),serde_json::to_vec_pretty(&serde_json::json!({
        "wall_cumulative_ns":cumulative,"setup_ns":setup_ns,"prefill_ns":prefill_ns,
        "warmup_prefill_ns":warmup_prefill_ns,"warmup_decode_ns":warmup_decode_ns,"restore_prefix_ns":restore_prefix_ns,
        "configuration":"cpu-gqa-rocket-linears",
        "process_cpu_ns":cpu_ns,"ppoll_wall_ns":ppoll_wall_ns,"linear_ms":linear,"attention_ms":attention,"gdn_ms":gdn,
        "other_ms":other,"wall_ms":total,"throughput_tps":128000./total,"stage_wall_overlap_ms":0,
        "overlap_definition":"exclusive synchronous caller stage spans; CPU time may overlap Rocket and is not added to wall"
    }))?)?;
    npu::v812_shadow_close()?;
    println!("V812_TIMING_COMPLETE 128");
    Ok(())
}
