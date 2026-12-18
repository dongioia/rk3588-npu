use super::*;
use crate::validation::BoardLock;
use clap::Parser;

fn equal(expected: &[f32], actual: &[f32], label: &str) -> Result<()> {
    ensure!(expected.len() == actual.len(), "{label}: logits shape");
    ensure!(
        expected.iter().chain(actual).all(|v| v.is_finite()),
        "{label}: nonfinite logits"
    );
    if let Some((index, (a, b))) = expected
        .iter()
        .zip(actual)
        .enumerate()
        .find(|(_, (a, b))| a.to_bits() != b.to_bits())
    {
        anyhow::bail!("{label}: logit {index}: {a} != {b}");
    }
    Ok(())
}

#[test]
#[ignore = "requires RK3588, RKNPU_MODEL=Qwen3-4B and RKNPU_TUNE_CACHE"]
fn paired_prefill_matches_serial_logits_and_cache() -> Result<()> {
    let _lock = BoardLock::acquire()?;
    let cli = crate::cli::Cli::try_parse_from([
        "infer",
        "--ctx-size",
        "4224",
        "--ubatch-size",
        "128",
        "--prefill-ubatches",
        "2",
        "run",
    ])?;
    let mut options = cli.model.options()?;
    options.tune_cache = std::env::var_os("RKNPU_TUNE_CACHE")
        .context("set RKNPU_TUNE_CACHE")?
        .into();
    crate::npu::configure_cpu(&mut options)?;
    let mut model = Dense::load(options)?;
    model.reserve(4224)?;
    model.prepare(128)?;
    let tokens: Vec<u32> = (1000..5224).collect();
    let continuation = [700, 701, 702, 703, 704, 705];
    for (history, prompt) in [
        (0, 256),
        (0, 257),
        (0, 384),
        (0, 512),
        (0, 513),
        (0, 1024),
        (0, 4096),
        (1, 256),
        (128, 256),
    ] {
        let mut reference = Vec::new();
        for lanes in [1, 2] {
            model.options.prefill_ubatches = lanes;
            model.reset()?;
            if history > 0 {
                model.prefill(&tokens[..history])?;
            }
            let mut values = vec![model.forward(&tokens[history..history + prompt])?.to_vec()];
            for token in continuation {
                values.push(model.forward(&[token])?.to_vec());
            }
            ensure!(
                model.position() == history + prompt + continuation.len(),
                "position mismatch"
            );
            if lanes == 1 {
                reference = values;
            } else {
                for (step, (a, b)) in reference.iter().zip(&values).enumerate() {
                    equal(
                        a,
                        b,
                        &format!("history={history}, prompt={prompt}, step={step}"),
                    )?;
                }
                ensure!(model.dual_groups > 0, "paired prefill was not exercised");
            }
        }
        eprintln!(
            "PASS paired prefill history={history}, prompt={prompt}, seven full logit rows bit-exact"
        );
    }
    model.options.prefill_ubatches = 1;
    model.reset()?;
    model.prefill(&tokens[..129])?;
    let expected = model.forward(&tokens[129..385])?.to_vec();
    model.options.prefill_ubatches = 2;
    model.reset()?;
    model.prefill(&tokens[..512])?;
    ensure!(model.truncate(129)?, "truncate unsupported");
    equal(
        &expected,
        model.forward(&tokens[129..385])?,
        "truncate and paired suffix",
    )?;
    let stats = model.stats();
    for name in [
        "tune_cache_misses",
        "tune_calls",
        "strategy_fallback_calls",
        "weight_reload_calls",
    ] {
        ensure!(
            stats[name].as_u64() == Some(0),
            "unexpected {name}: {}",
            stats[name]
        );
    }
    eprintln!("PASS paired prefill reset/truncate and cached strategies");
    Ok(())
}

#[cfg(feature = "model-gemma3")]
mod gemma3_tests {
    use super::*;

    fn config() -> Value {
        json!({
            "model_type": "gemma3_text",
            "rk_norm_convention": "effective",
            "hidden_size": 2560,
            "intermediate_size": 10240,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 262208,
            "num_hidden_layers": 34,
            "max_position_embeddings": 131072,
            "sliding_window": 1024,
            "sliding_window_pattern": 6,
            "hidden_activation": "gelu_pytorch_tanh",
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "rope_theta": 1_000_000.0,
            "rope_local_base_freq": 10_000.0,
            "rope_scaling": {"rope_type": "linear", "factor": 8.0},
            "query_pre_attn_scalar": 256,
        })
    }

    #[test]
    fn validates_gemma3_text_variant_and_context() -> Result<()> {
        let config = config();
        gemma3::validate(&config, 1024)?;
        assert!(gemma3::validate(&config, 1025).is_err());
        assert!(gemma3::validate(&config, 0).is_err());
        let mut gguf = config.clone();
        gguf["vocab_size"] = json!(262144);
        gemma3::validate(&gguf, 1024)?;
        for (field, value) in [
            ("rk_norm_convention", json!("offset")),
            ("head_dim", json!(320)),
            ("vocab_size", json!(262143)),
            ("sliding_window_pattern", json!(5)),
            ("query_pre_attn_scalar", json!(144)),
            ("rope_scaling", json!({"rope_type": "linear", "factor": 1.0})),
            ("attention_bias", json!(true)),
            ("attn_logit_softcapping", json!(50.)),
            ("final_logit_softcapping", json!(30.)),
            ("hidden_act", json!("silu")),
            ("layer_types", json!(["full_attention"])),
            ("tie_word_embeddings", json!(false)),
        ] {
            let mut invalid = config.clone();
            invalid[field] = value;
            assert!(gemma3::validate(&invalid, 1024).is_err(), "{field}");
        }
        Ok(())
    }

    #[test]
    fn gemma3_local_and_global_rope() -> Result<()> {
        let global_layers: Vec<_> = (0..34).filter(|&i| !gemma3::is_local(i)).collect();
        assert_eq!(global_layers, [5, 11, 17, 23, 29]);
        let cpu = Cpu::new(1)?;
        let local = Rope::new(9, 4, gemma3::LOCAL_THETA, 1.);
        let global = Rope::new(9, 4, 1_000_000., gemma3::GLOBAL_ROPE_FACTOR);
        for (rope, angles) in [(local, [8.0_f32, 0.08]), (global, [1.0_f32, 0.001])] {
            let mut query = [1., 1., 0., 0.];
            let epsilon = 1e-6;
            cpu.rope(
                &mut query,
                1,
                4,
                &[2., 3., 1., 1.],
                epsilon,
                &rope.cosine,
                &rope.sine,
                8,
            );
            let rms = (0.5 + epsilon).sqrt();
            for (i, phase) in angles.into_iter().enumerate() {
                let normalized = (i + 2) as f32 / rms;
                assert!((query[i] - normalized * phase.cos()).abs() < 1e-6);
                assert!((query[i + 2] - normalized * phase.sin()).abs() < 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn gemma3_geglu_uses_tanh_gelu_on_gate() -> Result<()> {
        let cpu = Cpu::new(2)?;
        let gate_up = [-1., 2., 2., -1., 0., 1., 4., 3.];
        let mut output = [0.; 4];
        gemma3::geglu(&cpu, &gate_up, &mut output, 2);
        for (&actual, expected) in output.iter().zip([-0.3176159, -1.9545977, 0., 2.523576]) {
            assert!((actual - expected).abs() < 1e-6);
        }
        let mut single = [0.; 2];
        gemma3::geglu(&cpu, &gate_up[..4], &mut single, 2);
        assert_eq!(single, output[..2]);
        Ok(())
    }

    #[test]
    #[ignore = "requires GEMMA_CHECKPOINT pointing to a converted Gemma 3 4B W4A8 checkpoint"]
    fn gemma3_cpu_loads_real_checkpoint() -> Result<()> {
        let path = std::path::PathBuf::from(
            std::env::var_os("GEMMA_CHECKPOINT").context("set GEMMA_CHECKPOINT")?,
        );
        let config: Value = serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
        super::super::super::registry::require(&config)?;
        gemma3::validate(&config, 1024)?;
        let loader = QuantLoader::new(TensorStore::open(&path)?, &config)?;
        let (h, f, d) = (2560, 10240, 256);
        let vocab = dimension(&config, "vocab_size")?;
        let embedding = loader.store.get("model.embed_tokens.weight")?;
        embedding.require_shape(&[vocab, h], "embedding")?;
        ensure!(embedding.floating(), "expected floating tied embedding");
        norm(&loader, "model.norm.weight", h)?;
        for i in 0..34 {
            let prefix = format!("model.layers.{i}");
            for (name, width) in [
                ("input_layernorm", h),
                ("post_attention_layernorm", h),
                ("pre_feedforward_layernorm", h),
                ("post_feedforward_layernorm", h),
                ("self_attn.q_norm", d),
                ("self_attn.k_norm", d),
            ] {
                norm(&loader, &format!("{prefix}.{name}.weight"), width)?;
            }
            for (name, n, k) in [
                ("self_attn.q_proj", 8 * d, h),
                ("self_attn.k_proj", 4 * d, h),
                ("self_attn.v_proj", 4 * d, h),
                ("self_attn.o_proj", h, 8 * d),
                ("mlp.gate_proj", f, h),
                ("mlp.up_proj", f, h),
                ("mlp.down_proj", h, f),
            ] {
                let name = format!("{prefix}.{name}");
                let matrix = loader.load(&name, n, k).with_context(|| name.clone())?;
                ensure!(
                    (matrix.bits, matrix.n, matrix.k) == (4, n, k)
                        && matrix.codes.len() == n * k
                        && matrix.scales.len() == n,
                    "invalid W4 matrix: {name}"
                );
            }
        }
        Ok(())
    }
}
