use super::super::attention;
use super::super::timings::{Phase, Timings};
use super::{Buffers, Execution, Mixer};
use crate::model::projection::Projection;
use crate::{
    layers::gated_delta::Projected,
    ops::{activation, norm},
};
use anyhow::Result;
use rayon::prelude::*;
use std::time::Instant;

impl Mixer {
    pub fn forward(
        &mut self,
        inputs: &Projection,
        w: &mut Buffers,
        e: &Execution<'_>,
        timings: &mut Timings,
    ) -> Result<usize> {
        let Execution {
            config: c,
            cpu,
            rows,
            position,
            index,
            trace,
            rope_positions,
            verify,
        } = *e;
        let h = c.hidden_size;
        let attended_width = match self {
            Mixer::Recurrent { weights, state } => {
                let (cw, vw, hv) = (c.gdn.conv_width(), c.gdn.value_width(), c.gdn.value_heads());
                let width = cw + vw + 2 * hv;
                let paired = timings.stage(Phase::Linear, "target GDN input projection", || -> Result<bool> {
                    let source = &w.normalized[..rows*h];
                    let target = &mut w.mixed[..rows*width];
                    if rows == 128 && !verify && !trace.enabled() &&
                        inputs.run_pair_contiguous(source, target, rows, cw+vw, 2*hv)? {
                        return Ok(true);
                    }
                    inputs.run(source, target, rows, &mut w.scatter)?;
                    Ok(false)
                })?;
                let (split_ms, copy_ms) =
                    timings.stage(Phase::Gdn, "target GDN state", || -> Result<(f64, f64)> {
                        let split_ms = if trace.enabled() {
                            let start = Instant::now();
                            let mut qkv = Vec::with_capacity(rows * cw);
                            for row in w.mixed[..rows * width].chunks(width) {
                                qkv.extend_from_slice(&row[..cw]);
                            }
                            let split_ms = start.elapsed().as_secs_f64() * 1000.;
                            trace.save(position, index, "gdn_qkv", &qkv)?;
                            split_ms
                        } else {
                            0.
                        };
                        let values = &w.mixed[..rows*width];
                        let input = if paired { Projected::from_pair(c.gdn, rows, values)? }
                            else { Projected::from_merged(c.gdn, rows, values)? };
                        if verify {
                            w.attended[..rows * vw].copy_from_slice(state.verify(
                                &cpu.pool,
                                weights,
                                input,
                                &mut w.recurrent,
                            )?);
                        } else {
                            state.forward_into(
                                &cpu.pool,
                                weights,
                                input,
                                &mut w.recurrent,
                                &mut w.attended[..rows * vw],
                            )?;
                        }
                        Ok((split_ms, 0.))
                    })?;
                timings.record_gdn_io(split_ms, copy_ms);
                vw
            }
            Mixer::Attention {
                cache,
                q_norm,
                k_norm,
            } => {
                let (q, kv, d) = (
                    c.num_attention_heads * c.head_dim,
                    c.num_key_value_heads * c.head_dim,
                    c.head_dim,
                );
                let width = 2 * q + 2 * kv;
                timings.stage(Phase::Linear, "target attention input projection", || {
                    inputs.run(
                        &w.normalized[..rows * h],
                        &mut w.mixed[..rows * width],
                        rows,
                        &mut w.scatter,
                    )
                })?;
                timings.stage(Phase::Cpu, "target QKV norm rope", || -> Result<()> {
                    if rows == 128 {
                        // Each worker owns a complete token, including its RoPE position.
                        anyhow::ensure!(rope_positions.len() == rows && q_norm.len() == d &&
                            k_norm.len() == d && q % d == 0, "QKV row geometry");
                        cpu.pool.install(|| w.mixed[..rows*width].par_chunks_exact(width)
                            .zip(w.query[..rows*q].par_chunks_exact_mut(q))
                            .zip(w.gate[..rows*q].par_chunks_exact_mut(q))
                            .zip(w.key[..rows*kv].par_chunks_exact_mut(kv))
                            .zip(w.value[..rows*kv].par_chunks_exact_mut(kv))
                            .zip(rope_positions.par_iter())
                            .try_for_each(|(((((row, query), gate), key), value), position)| -> Result<()> {
                                for ((pair, qh), gh) in row[..2*q].chunks_exact(2*d)
                                    .zip(query.chunks_exact_mut(d)).zip(gate.chunks_exact_mut(d)) {
                                    norm::rms_norm(&pair[..d], q_norm, c.epsilon, true, qh)?;
                                    gh.copy_from_slice(&pair[d..]);
                                }
                                norm::rms_norm(&row[2*q..2*q+kv], k_norm, c.epsilon, true, key)?;
                                value.copy_from_slice(&row[2*q+kv..]);
                                let position = std::slice::from_ref(position);
                                c.rope.apply(query, c.num_attention_heads, position)?;
                                c.rope.apply(key, c.num_key_value_heads, position)
                            }))?;
                    } else {
                    for (t, row) in w.mixed[..rows * width].chunks(width).enumerate() {
                        attention::split_query_gate(
                            &row[..2 * q],
                            d,
                            &mut w.query[t * q..(t + 1) * q],
                            &mut w.gate[t * q..(t + 1) * q],
                        )?;
                        w.key[t * kv..(t + 1) * kv].copy_from_slice(&row[2 * q..2 * q + kv]);
                        w.value[t * kv..(t + 1) * kv].copy_from_slice(&row[2 * q + kv..]);
                    }
                    norm::rms_norm(
                        &w.query[..rows * q],
                        q_norm,
                        c.epsilon,
                        true,
                        &mut w.norm_temp[..rows * q],
                    )?;
                    w.query[..rows * q].copy_from_slice(&w.norm_temp[..rows * q]);
                    norm::rms_norm(
                        &w.key[..rows * kv],
                        k_norm,
                        c.epsilon,
                        true,
                        &mut w.norm_temp[..rows * kv],
                    )?;
                    w.key[..rows * kv].copy_from_slice(&w.norm_temp[..rows * kv]);
                    c.rope.apply(
                        &mut w.query[..rows * q],
                        c.num_attention_heads,
                        rope_positions,
                    )?;
                    c.rope.apply(
                        &mut w.key[..rows * kv],
                        c.num_key_value_heads,
                        rope_positions,
                    )?;
                    }
                    trace.save(position, index, "query", &w.query[..rows * q])?;
                    trace.save(position, index, "key", &w.key[..rows * kv])?;
                    trace.save(position, index, "value", &w.value[..rows * kv])?;
                    Ok(())
                })?;
                timings.stage(Phase::Attention, "target attention", || {
                    unsafe extern "C" { fn r05_gqa_target(active:i32); }
                    struct TargetScope;
                    impl Drop for TargetScope {fn drop(&mut self){unsafe{r05_gqa_target(0);}}}
                    let _scope=TargetScope;
                    // The draft head uses layer index c.layers.len(). Preserve its own implementation.
                    unsafe { r05_gqa_target(i32::from(!verify && index>=0 && (index as usize)<c.layers.len())); }
                    cache.run(
                        &w.query[..rows * q],
                        &w.key[..rows * kv],
                        &w.value[..rows * kv],
                        &mut w.attended[..rows * q],
                        rows,
                        position,
                    )
                })?;
                if verify && rows > 1 {
                    timings.record_attention_verification(rows);
                }
                timings.stage(Phase::Cpu, "target attention gate", || {
                    let out = &mut w.attended[..rows * q];
                    let gate = &w.gate[..rows * q];
                    if rows < 128 {
                        return activation::sigmoid_gate(out, gate);
                    }
                    cpu.pool.install(|| out.par_chunks_mut(4096).zip(gate.par_chunks(4096))
                        .try_for_each(|(x, g)| activation::sigmoid_gate(x, g)))
                })?;
                q
            }
        };
        Ok(attended_width)
    }
}
