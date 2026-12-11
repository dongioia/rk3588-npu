//! Synchronous stage totals; fused Linear finish remains part of its call.
use crate::model::experts::timeline::Timeline;
use serde::Serialize;
use std::time::Instant;

#[derive(Default, Serialize)]
pub(super) struct Timings {
    linear_ms: f64,
    gdn_ms: f64,
    attention_ms: f64,
    cpu_ms: f64,
    cpu_scopes: std::collections::BTreeMap<String,[u64;7]>,
    gdn_split_ms: f64,
    gdn_output_copy_ms: f64,
    attention_verify_calls: usize,
    attention_verify_rows: usize,
    #[serde(skip)]
    timeline: Timeline,
    #[serde(skip)]
    context: (usize, usize, i32, bool),
}

pub(super) enum Phase {
    Linear,
    Gdn,
    Attention,
    Cpu,
}

impl Timings {
    pub fn merge(&mut self, other: Self) {
        self.linear_ms += other.linear_ms;
        self.gdn_ms += other.gdn_ms;
        self.attention_ms += other.attention_ms;
        self.cpu_ms += other.cpu_ms;
        for (key,times) in other.cpu_scopes {
            let sum=self.cpu_scopes.entry(key).or_default();
            for (dst,src) in sum.iter_mut().zip(times){ *dst+=src; }
        }
        self.gdn_split_ms += other.gdn_split_ms;
        self.gdn_output_copy_ms += other.gdn_output_copy_ms;
        self.attention_verify_calls += other.attention_verify_calls;
        self.attention_verify_rows += other.attention_verify_rows;
    }
    pub fn with_timeline(timeline: Timeline) -> Self {
        Self {
            timeline,
            ..Self::default()
        }
    }
    pub fn reset(&mut self) {
        *self = Self::with_timeline(self.timeline.clone());
    }
    pub fn context(&mut self, position: usize, rows: usize, layer: i32, verify: bool) {
        self.context = (position, rows, layer, verify);
    }
    pub fn stage<T>(
        &mut self,
        phase: Phase,
        name: &'static str,
        operation: impl FnOnce() -> T,
    ) -> T {
        let start = Instant::now();
        let result = if matches!(phase,Phase::Cpu) { self.cpu_scope(name.to_string(),operation) } else { self.measure(phase, operation) };
        self.span(name, start);
        result
    }
    pub fn trace<T>(&self, name: &'static str, operation: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let result = operation();
        self.span(name, start);
        result
    }
    pub fn span(&self, name: &'static str, start: Instant) {
        let (position, rows, layer, verify) = self.context;
        self.timeline.span(name, 0, start, || {
            serde_json::json!({
                "position":position,"rows":rows,"layer":layer,"verify":verify
            })
        });
    }
    pub fn record_attention_verification(&mut self, rows: usize) {
        self.attention_verify_calls += 1;
        self.attention_verify_rows += rows;
    }
    pub fn record_gdn_io(&mut self, split_ms: f64, output_copy_ms: f64) {
        self.gdn_split_ms += split_ms;
        self.gdn_output_copy_ms += output_copy_ms;
    }
    fn cpu_scope<T>(&mut self, key:String, operation:impl FnOnce()->T)->T{
        fn usage()->[u64;5]{
            let mut r=std::mem::MaybeUninit::<libc::rusage>::uninit();
            assert_eq!(unsafe{libc::getrusage(libc::RUSAGE_THREAD,r.as_mut_ptr())},0);
            let r=unsafe{r.assume_init()};
            let us=|x:libc::timeval|(x.tv_sec*1_000_000+x.tv_usec) as u64;
            [us(r.ru_utime)+us(r.ru_stime),r.ru_majflt as u64,r.ru_minflt as u64,r.ru_nivcsw as u64,r.ru_nvcsw as u64]
        }
        let u=usage();let start=Instant::now();let result=operation();
        let ns=start.elapsed().as_nanos() as u64;let v=usage();
        self.cpu_ms+=ns as f64/1e6;
        let acc=self.cpu_scopes.entry(key).or_default();acc[0]+=1;acc[1]+=ns;
        for i in 0..5{acc[i+2]+=v[i].saturating_sub(u[i]);}
        result
    }
    #[track_caller]
    pub fn measure<T>(&mut self, phase: Phase, operation: impl FnOnce() -> T) -> T {
        if matches!(phase,Phase::Cpu) {
            let site=std::panic::Location::caller();
            return self.cpu_scope(format!("{}:{}",site.file(),site.line()),operation);
        }
        let start = Instant::now();
        let result = operation();
        let milliseconds = start.elapsed().as_secs_f64() * 1000.0;
        *match phase {
            Phase::Linear => &mut self.linear_ms,
            Phase::Gdn => &mut self.gdn_ms,
            Phase::Attention => &mut self.attention_ms,
            Phase::Cpu => &mut self.cpu_ms,
        } += milliseconds;
        result
    }
}
