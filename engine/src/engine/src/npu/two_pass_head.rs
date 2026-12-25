//! Output head in two passes. A 4-bit copy of the weights on the NPU ranks the whole vocabulary, then the original
//! 8-bit rows give the best candidates their exact scores on the CPU, with the arithmetic of the 8-bit NPU path.
//! The NPU then reads half as many bytes per token. The other tokens keep their 4-bit scores, capped below the
//! candidates, so greedy and top-k answers do not change while their tokens are among the candidates. Sampling
//! without top-k sees slightly different odds for unlikely tokens, and perplexity needs the 8-bit head.
use super::{QuantMatrix, v812_cpu_linear::ColumnMatrix};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::sync::{OnceLock, atomic::{AtomicUsize, Ordering::Relaxed}};

/// Shape of the only output head in the frozen Rocket plan (ordinal 152).
pub(crate) const VOCAB: usize = 248_320;
pub(crate) const WIDTH: usize = 2560;
/// Two halves of the width. `split` keeps every 16-bit NPU sum of a half in range.
pub(crate) const K_TILE: usize = WIDTH / 2;
const GROUP: usize = 64;

/// RK_HEAD_CANDIDATES=0 (default) keeps the 8-bit head on the NPU. The native plan reads the same variable, so only
/// plain numbers pass: both sides must agree on the value.
fn parse(value: Option<&str>) -> Result<usize> {
    let Some(text) = value else { return Ok(0) };
    text.parse().ok().filter(|&c: &usize| (c == 0 || (64..=2048).contains(&c)) && c.to_string() == text)
        .ok_or_else(|| anyhow::anyhow!("RK_HEAD_CANDIDATES must be 0 or a number from 64 to 2048, not {text:?}"))
}
fn setting() -> Result<usize> {
    parse(std::env::var_os("RK_HEAD_CANDIDATES").map(|v| v.to_string_lossy().into_owned()).as_deref())
}
/// Refuse a bad setting before any head is loaded.
pub(crate) fn check() -> Result<()> {
    setting().map(|_| ())
}
pub(crate) fn candidates() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(|| setting().unwrap_or(0))
}
pub(crate) fn selected(n: usize, k: usize) -> bool {
    candidates() > 0 && (n, k) == (VOCAB, WIDTH)
}

/// How deep in the 4-bit ranking the exact best tokens were. A depth near the candidate count means too few candidates.
#[derive(Default)]
struct Depth { rows: AtomicUsize, best: AtomicUsize, top: AtomicUsize }
const TOP: usize = 20;

pub(crate) struct ExactRows { rows: ColumnMatrix, depth: Depth }

impl Drop for ExactRows {
    fn drop(&mut self) {
        let read = |x: &AtomicUsize| x.load(Relaxed);
        eprintln!("HEAD_TWO_PASS tokens={} deepest_best={} deepest_top{TOP}={} candidates={}",
                  read(&self.depth.rows), read(&self.depth.best), read(&self.depth.top), candidates());
    }
}

fn code(weight: f32, inverse: f32) -> f32 {
    (weight * inverse).round().clamp(-8.0, 7.0)
}

/// Largest 4-bit step count and squared error for one row, from the histograms of its two halves.
fn step(halves: &[[u32; 256]; 2]) -> Option<f32> {
    let peak = (0..256).filter(|&v| halves[0][v] + halves[1][v] > 0).map(|v| (v as i32 - 128).abs()).max()?.max(1);
    let mut best = (f32::INFINITY, None);
    for factor in [0.42, 0.48, 0.54, 0.6, 0.66, 0.72, 0.78, 0.85, 0.92, 1.0, 1.1, 1.25] {
        let size = peak as f32 * factor / 7.0;
        let (mut error, mut fits) = (0f32, true);
        for half in halves {
            // Activation nibbles are -8..=7, so these are the extreme sums of the half.
            let (mut high, mut low) = (0i64, 0i64);
            for (v, &count) in half.iter().enumerate() {
                let weight = v as f32 - 128.0;
                let q = code(weight, size.recip());
                error += count as f32 * (q * size - weight).powi(2);
                let (q, count) = (q as i64, i64::from(count));
                high += count * if q >= 0 { 7 * q } else { -8 * q };
                low += count * if q >= 0 { 8 * q } else { -7 * q };
            }
            fits &= high <= 32767 && low <= 32768;
        }
        if fits && error < best.0 {
            best = (error, Some(size));
        }
    }
    best.1
}

impl ExactRows {
    /// Keep the 8-bit rows for the CPU and return the 4-bit matrix for the NPU.
    pub(crate) fn split(mut matrix: QuantMatrix) -> Result<(Self, QuantMatrix)> {
        ensure!(matrix.bits == 8 && selected(matrix.n, matrix.k), "two-pass head needs the 8-bit G1 head");
        let rows = ColumnMatrix::from_g1(&matrix);
        let steps: Option<Vec<f32>> = (0..matrix.n).into_par_iter().map(|token| {
            let mut halves = [[0u32; 256]; 2];
            for (half, part) in halves.iter_mut().zip(rows.row(token).chunks_exact(K_TILE)) {
                for &w in part { half[(i32::from(w) + 128) as usize] += 1; }
            }
            step(&halves)
        }).collect();
        let steps = steps.ok_or_else(|| anyhow::anyhow!("a head row does not fit the 16-bit sums"))?;
        let inverse: Vec<f32> = steps.iter().map(|s| s.recip()).collect();
        let n = matrix.n;
        matrix.codes.par_chunks_exact_mut(n).for_each(|column| {
            for (w, inv) in column.iter_mut().zip(&inverse) { *w = code(f32::from(*w), *inv) as i8; }
        });
        for (scale, size) in matrix.scales.iter_mut().zip(&steps) { *scale *= size; }
        matrix.bits = 4;
        Ok((Self { rows, depth: Depth::default() }, matrix))
    }

    /// Replace the 4-bit scores of the best tokens with their exact ones.
    pub(crate) fn refine(&self, input: &[f32], scores: &mut [f32]) -> Result<()> {
        ensure!(input.len() == self.rows.k && scores.len() == self.rows.n, "two-pass head shape");
        let count = candidates().min(scores.len() / GROUP);
        // The count-th best group maximum is a floor that at least `count` tokens reach.
        let tops: Vec<f32> = scores.chunks_exact(GROUP).map(peak).collect();
        let mut order = tops.clone();
        let floor = *order.select_nth_unstable_by(count - 1, |a, b| b.total_cmp(a)).1;
        ensure!(floor.is_finite(), "nonfinite 4-bit head scores");
        let mut chosen: Vec<u32> = Vec::with_capacity(4 * count);
        for (group, _) in tops.iter().enumerate().filter(|(_, top)| **top >= floor) {
            let start = group * GROUP;
            chosen.extend((start..start + GROUP).filter(|&t| scores[t] >= floor).map(|t| t as u32));
        }
        let exact = self.rows.scores(input, &chosen)?;
        self.measure(&chosen, &exact, scores);
        let least = exact.iter().copied().fold(f32::INFINITY, f32::min).next_down();
        for (group, _) in tops.iter().enumerate().filter(|(_, top)| **top > least) {
            for score in &mut scores[group * GROUP..(group + 1) * GROUP] { *score = score.min(least); }
        }
        for (&token, &score) in chosen.iter().zip(&exact) { scores[token as usize] = score; }
        Ok(())
    }

    fn measure(&self, chosen: &[u32], exact: &[f32], fast: &[f32]) {
        let mut order: Vec<usize> = (0..chosen.len()).collect();
        let top = TOP.min(order.len());
        order.select_nth_unstable_by(top - 1, |&a, &b| exact[b].total_cmp(&exact[a]));
        order[..top].sort_unstable_by(|&a, &b| exact[b].total_cmp(&exact[a]));
        let depth = |i: usize| 1 + chosen.iter().filter(|&&t| fast[t as usize] > fast[chosen[i] as usize]).count();
        self.depth.rows.fetch_add(1, Relaxed);
        self.depth.best.fetch_max(depth(order[0]), Relaxed);
        self.depth.top.fetch_max(order[..top].iter().map(|&i| depth(i)).max().unwrap_or(0), Relaxed);
    }
}

#[cfg(target_arch = "aarch64")]
fn peak(group: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    // NEON is part of the baseline of this target and the group length is a multiple of 16.
    unsafe {
        let mut top = [vdupq_n_f32(f32::NEG_INFINITY); 4];
        for part in group.chunks_exact(16) {
            for (i, t) in top.iter_mut().enumerate() { *t = vmaxq_f32(*t, vld1q_f32(part.as_ptr().add(4 * i))); }
        }
        vmaxvq_f32(vmaxq_f32(vmaxq_f32(top[0], top[1]), vmaxq_f32(top[2], top[3])))
    }
}
#[cfg(not(target_arch = "aarch64"))]
fn peak(group: &[f32]) -> f32 {
    group.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn steps_keep_every_half_in_range() {
        // Every weight at the limit: no step fits, so loading stops with an error instead of an overflow.
        let mut halves = [[0u32; 256]; 2];
        halves[0][255] = K_TILE as u32;
        halves[1][0] = K_TILE as u32;
        assert!(step(&halves).is_none());
        let mut spread = [[0u32; 256]; 2];
        for half in &mut spread { for v in 0..K_TILE { half[128 + v % 60 - 30] += 1; } }
        let size = step(&spread).unwrap();
        for half in &spread {
            let sum: i64 = half.iter().enumerate().map(|(v, &c)| i64::from(c) * 8 * (code(v as f32 - 128.0, size.recip()) as i64).abs()).sum();
            assert!(sum <= 32768);
        }
    }
    #[test]
    fn only_plain_candidate_counts_pass() {
        assert_eq!((parse(None).unwrap(), parse(Some("0")).unwrap(), parse(Some("256")).unwrap()), (0, 0, 256));
        for bad in ["", "1", "63", "2049", " 256", "256x", "+256", "0256", "3000000000"] { assert!(parse(Some(bad)).is_err(), "{bad:?}"); }
    }
    #[test]
    fn group_peak_matches_a_scan() {
        let group: Vec<f32> = (0..GROUP).map(|i| ((i * 37) % 64) as f32 - 70.0).collect();
        assert_eq!(peak(&group), group.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    }
}
