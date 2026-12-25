//! Private independent decoder linear reference over logical checkpoint codes.
use super::QuantMatrix;
use anyhow::{Result, ensure};
use rayon::prelude::*;

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

unsafe extern "C" {
    fn g1w8_ledger(out:*mut u64);
    fn g1w8_rocket_i8_ctx_create(threads:i32)->*mut c_void;
    fn g1w8_rocket_i8_ctx_free(ctx:*mut c_void);
    fn g1w8_rocket_i8_weights_pack(ctx:*mut c_void,m:i32,k:i32,n:i32,b:*const i8)->*mut c_void;
    fn g1w8_rocket_i8_weights_free(ctx:*mut c_void,w:*mut c_void);
    fn g1w8_rocket_i8_weights_bytes(w:*const c_void)->usize;
    fn g1w8_rocket_matmul_int8_prepacked(ctx:*mut c_void,m:i32,k:i32,n:i32,
                                        a:*const i8,c:*mut i32,w:*mut c_void)->i32;
}

struct Resident { ctx:*mut c_void, weights:*mut c_void }
// Each context belongs to a single immutable matrix and all calls hold its mutex.
// The library joins its worker threads before returning the buffers to the caller.
unsafe impl Send for Resident {}
impl Drop for Resident {
    fn drop(&mut self) {
        unsafe { g1w8_rocket_i8_weights_free(self.ctx,self.weights); g1w8_rocket_i8_ctx_free(self.ctx); }
    }
}

static MODE:OnceLock<String>=OnceLock::new();
static QUALIFY:AtomicBool=AtomicBool::new(false);
static COUNTS:[AtomicU64;4]=[const { AtomicU64::new(0) };4];
pub(super) fn w8_counts()->[u64;6]{
    let mut totals=[0;6];
    for (out,count) in totals.iter_mut().zip(&COUNTS){*out=count.load(Relaxed);}
    unsafe{g1w8_ledger(totals[4..].as_mut_ptr());}
    totals
}
pub(super) fn w8_qualify(active:bool){QUALIFY.store(active,Relaxed);}
fn mode()->&'static str {MODE.get_or_init(||std::env::var("R05_W8_RESIDENT").unwrap_or_default())}

fn reference_accum(q:&[i8],weights:&[i8])->i32 {
    #[cfg(target_arch="aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod"){return unsafe{dot_s8(q,weights)};}
    q.iter().zip(weights).map(|(&x,&y)|i32::from(x)*i32::from(y)).sum()
}

fn run_w8(matrix:&ColumnMatrix,quant:&[i8],scales:&[f32],output:&mut[f32])->Result<()> {
    let (m,k,n)=(scales.len(),matrix.k,matrix.n);
    let mut raw=vec![0i32;m*n];
    let row_reference=|row:usize,dst:&mut[i32]|{
        for (c,value) in dst.iter_mut().enumerate(){
            *value=reference_accum(&quant[row*k..(row+1)*k],&matrix.columns[c*k..(c+1)*k]);
        }
    };
    if mode()=="cpu" {
        raw.par_chunks_mut(n).enumerate().for_each(|(row,dst)|row_reference(row,dst));
    } else {
        ensure!(mode()=="rocket","unknown resident W8 mode");
        let mut resident=matrix.resident.lock().map_err(|_|anyhow::anyhow!("W8 lock"))?;
        if resident.is_none(){
            let ctx=unsafe{g1w8_rocket_i8_ctx_create(3)};
            ensure!(!ctx.is_null(),"W8 context");
            let weights=unsafe{g1w8_rocket_i8_weights_pack(ctx,m as i32,k as i32,n as i32,matrix.columns.as_ptr())};
            if weights.is_null(){unsafe{g1w8_rocket_i8_ctx_free(ctx)};anyhow::bail!("W8 pack");}
            COUNTS[2].fetch_add(1,Relaxed);
            COUNTS[3].fetch_add(unsafe{g1w8_rocket_i8_weights_bytes(weights)} as u64,Relaxed);
            *resident=Some(Resident{ctx,weights});
        }
        let current=resident.as_ref().unwrap();
        ensure!(unsafe{g1w8_rocket_matmul_int8_prepacked(current.ctx,m as i32,k as i32,n as i32,
                    quant.as_ptr(),raw.as_mut_ptr(),current.weights)}==0,"W8 native execution");
        if QUALIFY.load(Relaxed){
            raw.par_chunks_exact(n).enumerate().try_for_each(|(row,actual)|->Result<()>{
                let mut expected=vec![0;n];row_reference(row,&mut expected);
                ensure!(expected==actual,"resident W8 i32 oracle row {}",row);Ok(())
            })?;
            COUNTS[1].fetch_add(1,Relaxed);
        }
    }
    output[..m*n].par_chunks_exact_mut(n).zip(raw.par_chunks_exact(n))
        .zip(scales.par_iter()).try_for_each(|((dst, acc), scale)| -> Result<()> {
            for ((value, &x), &weight) in dst.iter_mut().zip(acc).zip(&matrix.scales) {
                *value = (x as f32 * *scale) * weight;
            }
            ensure!(dst.iter().all(|x| x.is_finite()), "nonfinite resident W8 output");
            Ok(())
        })?;
    COUNTS[0].fetch_add(1,Relaxed);Ok(())
}

pub(super) struct ColumnMatrix {
    resident:Mutex<Option<Resident>>,
    pub(super) bits:u32,
    pub(super) k:usize,
    pub(super) n:usize,
    columns:Vec<i8>,
    scales:Vec<f32>,
}

impl ColumnMatrix {
    pub(super) fn from_g1(matrix:&QuantMatrix) -> Self {
        let (k,n)=(matrix.k,matrix.n);
        let mut columns=vec![0;k*n];
        // The G1 loader passes K-major codes, including concatenated projections.
        // Block columns to reuse the source cache lines; dot products stay contiguous.
        columns.par_chunks_mut(32*k).enumerate().for_each(|(block, dest)| {
            for (ki,row) in matrix.codes.chunks_exact(n).enumerate() {
                let src=&row[32*block..32*block+dest.len()/k];
                for (ci,&value) in src.iter().enumerate() { dest[ci*k+ki]=value; }
            }
        });
        Self{resident:Mutex::new(None),bits:matrix.bits,k,n,columns,scales:matrix.scales.clone()}
    }
    /// Weights of one output, contiguous.
    pub(super) fn row(&self,output:usize)->&[i8] {&self.columns[output*self.k..(output+1)*self.k]}
    /// Exact 8-bit result of selected outputs for one input row, with the rounding of the full product.
    pub(super) fn scores(&self,input:&[f32],outputs:&[u32])->Result<Vec<f32>> {
        let mut codes=vec![0i8;self.k];
        let scale=quantize(input,&mut codes)?;
        Ok(outputs.iter().map(|&o|(reference_accum(&codes,self.row(o as usize)) as f32*scale)*self.scales[o as usize]).collect())
    }
}

fn quantize(input: &[f32], quant: &mut [i8]) -> Result<f32> {
    ensure!(input.iter().all(|x| x.is_finite()),"nonfinite independent linear input");
    let maximum=input.iter().fold(0f32, |m,x|m.max(x.abs()));
    let scale=if maximum==0. {1.} else {(maximum/127.).max(f32::MIN_POSITIVE)};
    let inverse=scale.recip();
    for (q,a) in quant.iter_mut().zip(input) { *q=(a*inverse).round().clamp(-127.,127.) as i8; }
    Ok(scale)
}

// M128 projection input. The scalar quantizer remains the independent
// partial-sum oracle. Integer max of the magnitude bits also detects NaN/Inf.
#[cfg(target_arch="aarch64")]
fn quantize_prefill(row: &[f32], codes: &mut [i8]) -> Result<f32> {
    use std::arch::aarch64::*;
    if row.len() != codes.len() || row.len() % 16 != 0 {
        return quantize(row, codes);
    }
    unsafe {
        let mask = vdupq_n_u32(0x7fff_ffff);
        let mut largest = [vdupq_n_u32(0); 4];
        for block in row.chunks_exact(16) {
            for (part, max) in largest.iter_mut().enumerate() {
                let x = vreinterpretq_u32_f32(vld1q_f32(block.as_ptr().add(4*part)));
                *max = vmaxq_u32(*max, vandq_u32(x, mask));
            }
        }
        let bits = vmaxvq_u32(vmaxq_u32(vmaxq_u32(largest[0], largest[1]),
                                        vmaxq_u32(largest[2], largest[3])));
        let maximum = f32::from_bits(bits);
        ensure!(maximum.is_finite(), "nonfinite independent linear input");
        let scale = if maximum == 0.0 {1.0} else {(maximum/127.0).max(f32::MIN_POSITIVE)};
        let inverse = vdupq_n_f32(scale.recip());
        for (src, dst) in row.chunks_exact(16).zip(codes.chunks_exact_mut(16)) {
            let convert = |i| vcvtaq_s32_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(i)), inverse));
            let lo = vcombine_s16(vqmovn_s32(convert(0)), vqmovn_s32(convert(4)));
            let hi = vcombine_s16(vqmovn_s32(convert(8)), vqmovn_s32(convert(12)));
            let bytes = vcombine_s8(vqmovn_s16(lo), vqmovn_s16(hi));
            vst1q_s8(dst.as_mut_ptr(), vmaxq_s8(bytes, vdupq_n_s8(-127)));
        }
        Ok(scale)
    }
}
#[cfg(not(target_arch="aarch64"))]
use quantize as quantize_prefill;

pub(super) fn partials(matrix:&ColumnMatrix, input:&[f32], tile:usize, rows:usize) -> Result<Vec<i32>> {
    let (k,n)=(matrix.k,matrix.n);
    ensure!(rows>0 && input.len()>=rows*k && tile>0 && tile<=k && k<=16384,"V8-12 partial shape");
    if rows>1 {
        if matrix.bits == 4 { return batch_partials_w4(matrix,input,tile,rows); }
        ensure!(matrix.bits == 8, "N4G W8 partial dtype");
        let mut out = vec![0; k.div_ceil(tile)*n*rows];
        for (r, row) in input[..rows*k].chunks_exact(k).enumerate() {
            for (i, value) in partials(matrix,row,tile,1)?.into_iter().enumerate() {
                out[i*rows+r]=value;
            }
        }
        return Ok(out);
    }
    let mut q=vec![0i8;k];
    quantize(&input[..k],&mut q)?;
    let lanes=if matrix.bits==4 {2} else {1};
    let waves=k.div_ceil(tile);
    let mut out=vec![0i32;waves*n*lanes];
    for (w,segment) in out.chunks_exact_mut(n*lanes).enumerate() {
        let start=w*tile;
        let stop=(start+tile).min(k);
        segment.par_chunks_exact_mut(lanes).enumerate().for_each(|(col,z)| {
            let weight=&matrix.columns[col*k+start..col*k+stop];
            if lanes==1 {
                z[0]=q[start..stop].iter().zip(weight).fold(0,|s,(&a,&b)|s+i32::from(a)*i32::from(b));
            } else {
                for (&a,&b) in q[start..stop].iter().zip(weight) {
                    let biased=i32::from(a)+128;
                    z[0]+=(biased/16-8)*i32::from(b);
                    z[1]+=(biased%16-8)*i32::from(b);
                }
            }
        });
    }
    ensure!(lanes==1 || out.iter().all(|x|i16::try_from(*x).is_ok()),"V8-12 W4 partial cannot fit INT16");
    Ok(out)
}

// Wave, column, then interleaved high/low lanes for each logical row.
fn batch_partials_w4(matrix:&ColumnMatrix, input:&[f32], tile:usize, rows:usize)->Result<Vec<i32>> {
    ensure!(matrix.bits==4,"batched reference only supports W4");
    let (k,n)=(matrix.k,matrix.n);
    let mut a=vec![0i8;2*rows*k];
    for (x,z) in input[..rows*k].chunks_exact(k).zip(a.chunks_exact_mut(2*k)) {
        let (hi,lo)=z.split_at_mut(k);
        quantize(x,hi)?;
        for (hi,lo) in hi.iter_mut().zip(lo) {
            *lo=(*hi as u8 & 15) as i8-8;
            *hi >>= 4;
        }
    }
    #[cfg(target_arch="aarch64")]
    let simd=std::arch::is_aarch64_feature_detected!("dotprod");
    let mut out=vec![0;k.div_ceil(tile)*n*2*rows];
    out.par_chunks_exact_mut(2*rows).enumerate().for_each(|(i,dst)| {
        let (wave,c)=(i/n,i%n);
        let start=wave*tile;
        let stop=(start+tile).min(k);
        let w=&matrix.columns[c*k+start..c*k+stop];
        for (lane,z) in a.chunks_exact(k).zip(dst) {
            let x=&lane[start..stop];
            let scalar=|| x.iter().zip(w).map(|(&a,&b)|i32::from(a)*i32::from(b)).sum();
            #[cfg(target_arch="aarch64")]
            let sum=if simd {unsafe{dot_s8(x,w)}} else {scalar()};
            #[cfg(not(target_arch="aarch64"))]
            let sum=scalar();
            *z=sum;
        }
    });
    ensure!(out.iter().all(|x|i16::try_from(*x).is_ok()),"V10 W4 partial cannot fit INT16");
    Ok(out)
}

pub(super) fn run(matrix: &ColumnMatrix, input: &[f32], output: &mut [f32],
                  rows: usize, swiglu: bool) -> Result<()> {
    let (k,n) = (matrix.k,matrix.n);
    ensure!(rows > 0 && k > 0 && k <= 16384 && n > 0 && matrix.columns.len()==k*n && matrix.scales.len()==n,
            "invalid independent linear dimensions");
    ensure!(!swiglu || (matrix.bits == 4 && n % 2 == 0), "invalid independent SwiGLU shape");
    let width = if swiglu { n/2 } else { n };
    ensure!(input.len() >= rows*k && output.len() >= rows*width, "short independent linear tensors");
    if rows>1 {return exact_batch(matrix,input,output,rows,swiglu);}
    let mut quant = vec![0i8;k];
    let mut full = if swiglu { vec![0f32;n] } else { Vec::new() };
    for (a,c) in input[..rows*k].chunks_exact(k).zip(output[..rows*width].chunks_exact_mut(width)) {
        let scale=quantize(a,&mut quant)?;
        let target=&mut *if swiglu { &mut full[..] } else { &mut *c };
        target.par_iter_mut().enumerate().for_each(|(col,y)| {
            let weights=&matrix.columns[col*k..(col+1)*k];
            // int32 bound: 16384 * 127 * 128 < INT32_MAX.
            let sum=quant.iter().zip(weights).fold(0i32, |s,(&a,&b)| s+i32::from(a)*i32::from(b));
            *y=(sum as f32 * scale) * matrix.scales[col];
        });
        if swiglu {
            for (i,y) in c.iter_mut().enumerate() {
                let gate=full[i];
                *y=(gate/(1.+(-gate).exp()))*full[i+width];
            }
        }
        ensure!(c.iter().all(|x| x.is_finite()),"nonfinite independent linear output");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_dynamic_a8_with_two_rows_and_signed_weights() {
        let m=ColumnMatrix::from_g1(&QuantMatrix {bits:8,k:3,n:2,codes:vec![1,-3,-2,4,5,-1],scales:vec![0.5,0.25]});
        let mut out=[0.;4];
        run(&m,&[127.,-5.,2.,0.,0.,0.],&mut out,2,false).unwrap();
        assert_eq!(out,[73.5,-100.75,0.,0.]);
        assert_eq!(partials(&m,&[127.,-5.,2.],2,1).unwrap(),[137,-401,10,-2]);
    }
    #[test]
    fn swiglu_keeps_column_pairing() {
        let m=ColumnMatrix::from_g1(&QuantMatrix {bits:4,k:1,n:4,codes:vec![0,1,2,4],scales:vec![1.;4]});
        let mut out=[0.;2];
        run(&m,&[1.],&mut out,1,true).unwrap();
        assert_eq!(out[0],0.);
        assert!((out[1]-4./(1.+(-1f32).exp())).abs()<1e-6);
        assert!(run(&m,&[f32::NAN],&mut out,1,true).is_err());
    }
}

// Exact batched CPU prefill: column chunks reuse integer weights across the
// rows. Integer additions cannot overflow under the checked K bound.
#[cfg(target_arch="aarch64")]
#[target_feature(enable="dotprod")]
unsafe fn dot_s8(a:&[i8],b:&[i8])->i32 {
    use std::arch::aarch64::*;
    let mut z=vdupq_n_s32(0);
    let n=a.len()/16*16;
    for i in (0..n).step_by(16) {
        let x=unsafe{vld1q_s8(a.as_ptr().add(i))};
        let y=unsafe{vld1q_s8(b.as_ptr().add(i))};
        unsafe{std::arch::asm!("sdot {z:v}.4s, {x:v}.16b, {y:v}.16b",z=inout(vreg) z,x=in(vreg) x,y=in(vreg) y,options(pure,nomem,nostack));}
    }
    a[n..].iter().zip(&b[n..]).fold(vaddvq_s32(z),|s,(&x,&y)|s+i32::from(x)*i32::from(y))
}


#[cfg(target_arch="aarch64")]
#[target_feature(enable="dotprod")]
unsafe fn dot_s8_four(q:&[i8], weight:&[i8]) -> [i32;4] {
    use std::arch::aarch64::*;
    let k=weight.len();
    debug_assert_eq!(q.len(),4*k);
    let aligned=k/16*16;
    let mut acc=[vdupq_n_s32(0);4];
    for i in (0..aligned).step_by(16) {
        let w=unsafe { vld1q_s8(weight.as_ptr().add(i)) };
        for (row,sum) in acc.iter_mut().enumerate() {
            let a=unsafe { vld1q_s8(q.as_ptr().add(row*k+i)) };
            unsafe {
                std::arch::asm!("sdot {s:v}.4s, {a:v}.16b, {w:v}.16b",
                    s=inout(vreg) *sum, a=in(vreg) a, w=in(vreg) w, options(pure,nomem,nostack));
            }
        }
    }
    let mut sums=acc.map(|v| vaddvq_s32(v));
    for (row,sum) in sums.iter_mut().enumerate() {
        for i in aligned..k {
            *sum+=i32::from(q[row*k+i])*i32::from(weight[i]);
        }
    }
    sums
}

fn exact_batch(matrix:&ColumnMatrix,input:&[f32],output:&mut[f32],rows:usize,swiglu:bool) -> Result<()> {
    static FOUR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let four = matrix.bits==8 && rows==128 &&
        *FOUR.get_or_init(|| std::env::var("R05_W8_X4").as_deref()==Ok("1"));
    exact_batch_impl(matrix,input,output,rows,swiglu,four)
}

fn exact_batch_impl(matrix:&ColumnMatrix,input:&[f32],output:&mut[f32],rows:usize,swiglu:bool,four:bool) -> Result<()> {
    let (k,n)=(matrix.k,matrix.n);
    let mut q=vec![0i8;rows*k];
    let scales = if rows == 128 {
        input[..rows*k].par_chunks_exact(k).zip(q.par_chunks_exact_mut(k))
            .map(|(row, codes)| quantize_prefill(row, codes)).collect::<Result<Vec<_>>>()?
    } else {
        input[..rows*k].chunks_exact(k).zip(q.chunks_exact_mut(k))
            .map(|(row, codes)| quantize(row, codes)).collect::<Result<Vec<_>>>()?
    };
    if matrix.bits==8 && (rows,k,n)==(128,9216,2560) && !swiglu && !mode().is_empty() && mode()!="0" {
        return run_w8(matrix,&q,&scales,output);
    }

    #[cfg(target_arch="aarch64")]
    let simd=std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(target_arch="aarch64")]
    if simd && !swiglu && matrix.bits==8 && rows==128 && k==2560 && n<=256 && n%4==0 {
        unsafe extern "C" { fn r05_gate_dot_four(q:*const i8, w:*const i8, k:usize, out:*mut i32); }
        static OBSERVED:std::sync::Once=std::sync::Once::new();
        OBSERVED.call_once(||eprintln!("R05_W8_GATE_4X4 rows={rows} k={k} n={n}"));
        output[..rows*n].par_chunks_exact_mut(4*n).enumerate().for_each(|(batch, block)| {
            let input=&q[batch*4*k..(batch+1)*4*k];
            for col in (0..n).step_by(4) {
                let w=&matrix.columns[col*k..(col+4)*k];
                let mut sums=[0i32;16];
                unsafe { r05_gate_dot_four(input.as_ptr(), w.as_ptr(), k, sums.as_mut_ptr()); }
                for row in 0..4 {
                    for j in 0..4 {
                        block[row*n+col+j]=(sums[row*4+j] as f32 * scales[batch*4+row])*matrix.scales[col+j];
                    }
                }
            }
        });
        ensure!(output[..rows*n].iter().all(|v|v.is_finite()),"nonfinite prefill output");
        return Ok(());
    }
    let mut tile=vec![0f32;rows*n];
    tile.par_chunks_exact_mut(rows).enumerate().for_each(|(col,cs)| {
        let w=&matrix.columns[col*k..(col+1)*k];
        #[cfg(target_arch="aarch64")]
        if four && simd && rows % 4 == 0 {
            for (group,destination) in cs.chunks_exact_mut(4).enumerate() {
                let r=group*4;
                let sums=unsafe { dot_s8_four(&q[r*k..(r+4)*k],w) };
                for (offset,value) in destination.iter_mut().enumerate() {
                    *value=(sums[offset] as f32*scales[r+offset])*matrix.scales[col];
                }
            }
            return;
        }
        #[cfg(not(target_arch="aarch64"))]
        let _ = four;
        for (r,z) in cs.iter_mut().enumerate() {
            let a=&q[r*k..(r+1)*k];
            let scalar=|| a.iter().zip(w).fold(0i32,|s,(&x,&y)|s+i32::from(x)*i32::from(y));
            #[cfg(target_arch="aarch64")]
            let sum=if simd {unsafe{dot_s8(a,w)}} else {scalar()};
            #[cfg(not(target_arch="aarch64"))]
            let sum=scalar();
            *z=(sum as f32*scales[r])*matrix.scales[col];
        }
    });
    let width=if swiglu {n/2} else {n};
    output[..rows*width].par_chunks_exact_mut(width).enumerate().for_each(|(r,out)| {
        for (c,y) in out.iter_mut().enumerate() {
            let gate=tile[c*rows+r];
            *y=if swiglu {(gate/(1.+(-gate).exp()))*tile[(c+width)*rows+r]} else {gate};
        }
    });
    ensure!(output[..rows*width].iter().all(|x|x.is_finite()),"nonfinite prefill output");
    Ok(())
}

#[cfg(test)]
#[test]
#[cfg(target_arch="aarch64")]
fn r05_w8_four_exact_signed_rows() {
    assert!(std::arch::is_aarch64_feature_detected!("dotprod"), "AArch64 dotprod fixture required");
    for k in [1usize,15,16,17,257,2560] {
        let q:Vec<i8>=(0..4*k).map(|i|(i.wrapping_mul(47usize) as u8) as i8).collect();
        let w:Vec<i8>=(0..k).map(|i|(i.wrapping_mul(31usize) as u8) as i8).collect();
        let got=unsafe { dot_s8_four(&q,&w) };
        let expected:[i32;4]=std::array::from_fn(|r|q[r*k..(r+1)*k].iter().zip(&w)
            .map(|(&a,&b)|i32::from(a)*i32::from(b)).sum());
        assert_eq!(got,expected);
    }
    let (k,n,rows)=(257,12,128);
    let matrix=ColumnMatrix::from_g1(&QuantMatrix{bits:8,k,n,
        codes:(0..k*n).map(|i|(i*23) as i8).collect(),scales:(0..n).map(|i|0.01*(i+1) as f32).collect()});
    let x:Vec<f32>=(0..rows*k).map(|i|((i*37%251) as f32-125.)*0.003).collect();
    for fused in [false,true] {
        let width=if fused {n/2} else {n};
        let mut a=vec![0.;rows*width];let mut b=a.clone();
        exact_batch_impl(&matrix,&x,&mut a,rows,fused,false).unwrap();
        exact_batch_impl(&matrix,&x,&mut b,rows,fused,true).unwrap();
        assert!(a.iter().zip(b).all(|(a,b)|a.to_bits()==b.to_bits()));
    }
}

#[cfg(test)]
#[test]
fn v812_batch_matches_independent_rows_including_simd_tail() {
    let m=ColumnMatrix::from_g1(&QuantMatrix {bits:4,k:33,n:8,
        codes:(0..264).map(|i|(i%16) as i8-8).collect(),scales:vec![0.125;8]});
    let a:Vec<f32>=(0..99).map(|i|(i%23) as f32*0.25-1.).collect();
    let p=partials(&m,&a,19,3).unwrap();
    for r in 0..3 {
        let one=partials(&m,&a[r*33..(r+1)*33],19,1).unwrap();
        assert_eq!(p.chunks_exact(6).flat_map(|z|z[2*r..2*r+2].iter().copied()).collect::<Vec<_>>(),one);
    }
    for fused in [false,true] {
        let width=if fused {4} else {8};
        let mut got=vec![0.;3*width];let mut want=got.clone();
        exact_batch(&m,&a,&mut got,3,fused).unwrap();
        for (r,o) in want.chunks_exact_mut(width).enumerate(){run(&m,&a[r*33..(r+1)*33],o,1,fused).unwrap();}
        assert_eq!(got.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),want.iter().map(|x|x.to_bits()).collect::<Vec<_>>());
    }
}

