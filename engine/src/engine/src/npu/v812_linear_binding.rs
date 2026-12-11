//! Frozen G1 M=1 dispatch order. The diagnostic calls the same validator a Rocket hook requires.
use anyhow::{Result,ensure};
use std::cell::RefCell;
use std::io::Write;
use std::path::Path;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(super) struct Call(pub u32,pub usize,pub usize,pub u32,pub bool); // bits, K, N, native domain, fused
const PLAN: &[Call]=&include!("v812_order.inc.rs");

pub(super) fn prefill_progress(ordinal:i32,verify:bool,backend:&str,ns:Option<u128>)->Result<()> {
    let phase=if verify {"check"} else {"resident"};
    if let Some(ns)=ns { eprintln!("V10_LINEAR {ordinal} {backend} {ns}"); }
    if let Some(path)=std::env::var_os("ROCK_PROGRESS") {
        std::fs::write(path,format!("prefill128 {phase} {ordinal} {backend}"))?;
    }
    Ok(())
}

thread_local! {static TRACE: RefCell<Option<Vec<Call>>>=const {RefCell::new(None)};}

pub fn begin() -> Result<()> {
    TRACE.with_borrow_mut(|state| {
        ensure!(state.is_none(),"V8-12 nested token instrumentation");
        *state=Some(Vec::with_capacity(PLAN.len()));
        Ok(())
    })
}

pub(super) fn record(call: Call) {
    TRACE.with_borrow_mut(|state| {
        if let Some(trace)=state {trace.push(call);}
    });
}

pub fn finish(path:&Path) -> Result<()> {
    let trace=TRACE.with_borrow_mut(|state| state.take()).ok_or_else(||anyhow::anyhow!("V8-12 no active token"))?;
    let mut output=std::io::BufWriter::new(std::fs::File::create_new(path)?);
    writeln!(output,"ordinal,bits,k,n,domain,fused")?;
    for (ordinal,&Call(bits,k,n,domain,fused)) in trace.iter().enumerate() {
        writeln!(output,"{ordinal},{bits},{k},{n},{domain},{}",u8::from(fused))?;
    }
    output.flush()?;
    validate(&trace)
}

fn validate(trace:&[Call]) -> Result<()> {
    ensure!(trace.len()==PLAN.len(),"V8-12 token dispatched {} linears, expected {}",trace.len(),PLAN.len());
    for (ordinal,(actual,expected)) in trace.iter().zip(PLAN).enumerate() {
        ensure!(actual==expected,"V8-12 ordinal {ordinal}: actual {actual:?}, expected {expected:?}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_domain_change_or_incomplete_dispatch() {
        assert_eq!(PLAN.len(),153);
        assert!(validate(PLAN).is_ok());
        assert!(validate(&PLAN[..152]).is_err());
        let mut drift=PLAN.to_vec();
        drift[0].3 ^= 1;
        assert!(validate(&drift).is_err());
    }
}
