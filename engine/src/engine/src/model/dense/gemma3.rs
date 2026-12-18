use crate::model::cpu::Cpu;
use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde_json::Value;

pub(super) const LOCAL_THETA: f32 = 10_000.0;
pub(super) const GLOBAL_ROPE_FACTOR: f32 = 8.0;
pub(super) const QUERY_PRE_ATTN_SCALAR: f32 = 256.0;
const WINDOW: usize = 1024;
const WINDOW_PATTERN: usize = 6;

pub(super) fn is_local(layer: usize) -> bool {
    !(layer + 1).is_multiple_of(WINDOW_PATTERN)
}

pub(super) fn validate(config: &Value, context: usize) -> Result<()> {
    ensure!(
        config["rk_norm_convention"] == "effective",
        "Gemma 3 requires rk_norm_convention=effective"
    );
    for (name, value) in [
        ("hidden_size", 2560),
        ("intermediate_size", 10240),
        ("num_attention_heads", 8),
        ("num_key_value_heads", 4),
        ("head_dim", 256),
        ("num_hidden_layers", 34),
        ("max_position_embeddings", 131072),
        ("sliding_window", WINDOW as u64),
        ("sliding_window_pattern", WINDOW_PATTERN as u64),
    ] {
        ensure!(
            config[name].as_u64() == Some(value),
            "unsupported Gemma 3 {name}"
        );
    }
    ensure!(
        matches!(config["vocab_size"].as_u64(), Some(262144 | 262208)),
        "unsupported Gemma 3 vocab_size"
    );
    ensure!(
        (1..=WINDOW).contains(&context),
        "Gemma 3 supports context sizes from 1 to {WINDOW}"
    );
    let act = &config["hidden_activation"];
    let act_alias = &config["hidden_act"];
    let gelu = "gelu_pytorch_tanh";
    ensure!(
        (act == gelu || act_alias == gelu)
            && (act.is_null() || act == gelu)
            && (act_alias.is_null() || act_alias == gelu),
        "Gemma 3 requires gelu_pytorch_tanh"
    );
    ensure!(
        config["rms_norm_eps"].as_f64() == Some(1e-6) && config["tie_word_embeddings"] == true,
        "Gemma 3 requires RMS epsilon 1e-6 and tied embeddings"
    );
    let scale = &config["rope_scaling"];
    ensure!(
        config["rope_theta"].as_f64() == Some(1_000_000.0)
            && config["rope_local_base_freq"].as_f64() == Some(LOCAL_THETA as f64)
            && scale.as_object().is_some_and(|s| s.len() == 2)
            && scale["rope_type"] == "linear"
            && scale["factor"].as_f64() == Some(GLOBAL_ROPE_FACTOR as f64),
        "Gemma 3 requires local RoPE at theta 10000 and global RoPE at theta 1000000 with linear factor 8"
    );
    let query_scale = &config["query_pre_attn_scalar"];
    ensure!(
        query_scale.is_null() || query_scale.as_f64() == Some(QUERY_PRE_ATTN_SCALAR as f64),
        "unsupported Gemma 3 query_pre_attn_scalar"
    );
    for name in ["attention_bias", "mlp_bias"] {
        ensure!(
            config[name].is_null() || config[name] == false,
            "unsupported Gemma 3 {name}"
        );
    }
    for name in [
        "attn_logit_softcapping",
        "final_logit_softcapping",
        "rope_parameters",
        "num_experts",
        "num_local_experts",
        "text_config",
        "vision_config",
    ] {
        ensure!(config[name].is_null(), "unsupported Gemma 3 {name}");
    }
    ensure!(
        config["use_sliding_window"].is_null() || config["use_sliding_window"] == true,
        "Gemma 3 requires sliding-window attention"
    );
    let types = &config["layer_types"];
    ensure!(
        types.is_null()
            || types.as_array().is_some_and(|types| {
                types.len() == 34
                    && types.iter().enumerate().all(|(i, value)| {
                        let expected = if is_local(i) {
                            "sliding_attention"
                        } else {
                            "full_attention"
                        };
                        value == expected
                    })
            }),
        "unsupported Gemma 3 layer_types"
    );
    Ok(())
}

pub(super) struct PostNorms {
    pub attention: Vec<f32>,
    pub feedforward: Vec<f32>,
}

pub(super) fn geglu(cpu: &Cpu, gate_up: &[f32], output: &mut [f32], width: usize) {
    let row = |output: &mut [f32], gate_up: &[f32]| {
        let (gate, up) = gate_up.split_at(width);
        for ((y, &x), &u) in output.iter_mut().zip(gate).zip(up) {
            let phase = 0.797_884_6 * (x + 0.044_715 * x * x * x);
            *y = (0.5 * x * (1.0 + phase.tanh())) * u;
        }
    };
    if output.len() == width {
        row(output, gate_up);
    } else {
        cpu.pool.install(|| {
            output
                .par_chunks_mut(width)
                .zip(gate_up.par_chunks(2 * width))
                .for_each(|(y, x)| row(y, x));
        });
    }
}
