//! The model's shape, read from `config.json` (`text_config` of `Qwen4MoeForConditionalGeneration`).
//! Only what the engine needs is parsed; everything else in the file is ignored.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub hidden_size: u32,
    pub num_hidden_layers: u32,
    pub layer_types: Vec<String>,
    pub vocab_size: u32,
    pub rms_norm_eps: f64,
    // attention
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    /// Also accepted inside `rope_parameters` (the OpenVINO export's config.json).
    #[serde(default)]
    pub partial_rotary_factor: f64,
    pub output_gate_type: String,
    // gated delta net
    pub linear_num_key_heads: u32,
    pub linear_num_value_heads: u32,
    pub linear_key_head_dim: u32,
    pub linear_value_head_dim: u32,
    pub linear_conv_kernel_dim: u32,
    // sparse-attention indexer
    pub indexer_n_heads: u32,
    pub indexer_head_dim: u32,
    pub indexer_kv_heads: u32,
    pub indexer_compress_ratio: u32,
    pub indexer_budget: u32,
    // hyper-connections
    pub hc_count: u32,
    pub hc_lowrank: u32,
    // MoE
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub moe_intermediate_size: u32,
    pub shared_expert_intermediate_size: u32,
    // PLE n-gram embedding
    pub ple_layer_ids: Vec<u32>,
    pub ple_embed_dim: u32,
    pub ple_conv_kernel_size: u32,
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    pub ngram_vocab_size_base: u64,
    pub split_ngram_parts: u32,
    // MTP
    pub mtp_num_hidden_layers: u32,
    pub rope_parameters: RopeParameters,
    pub max_position_embeddings: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f64,
    pub mrope_section: Vec<u32>,
    pub mrope_interleaved: bool,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct Config {
    model_type: String,
    text_config: TextConfig,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet (linear attention).
    Gdn,
    /// Sparse attention with the block indexer.
    Attn,
}

/// The engine's view of the model.
#[derive(Debug, Clone)]
pub struct ModelDesc {
    pub cfg: TextConfig,
    pub layers: Vec<LayerKind>,
    /// 0-based decoder layer that holds the PLE module. The config's `ple_layer_ids` is 1-based.
    pub ple_layer: u32,
}

impl ModelDesc {
    pub fn load(model_dir: &Path) -> Result<ModelDesc> {
        let path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        let c: Config = serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
        // qwen4_exp: the same architecture under its other name (the GPTQ int4 checkpoint)
        if c.model_type != "qwen4_moe" && c.model_type != "qwen4_exp" {
            bail!("model_type {} is not qwen4_moe / qwen4_exp", c.model_type);
        }
        let mut t = c.text_config;
        if t.partial_rotary_factor == 0.0 {
            t.partial_rotary_factor = t.rope_parameters.partial_rotary_factor.context("partial_rotary_factor missing (text_config and rope_parameters)")?;
        }
        if t.layer_types.len() != t.num_hidden_layers as usize {
            bail!("layer_types has {} entries for {} layers", t.layer_types.len(), t.num_hidden_layers);
        }
        let layers = t
            .layer_types
            .iter()
            .map(|s| match s.as_str() {
                "linear_attention" => Ok(LayerKind::Gdn),
                "full_attention" | "indexed_attention" => Ok(LayerKind::Attn),
                other => bail!("unknown layer type {other}"),
            })
            .collect::<Result<Vec<_>>>()?;
        if t.ple_layer_ids.len() != 1 || t.ple_layer_ids[0] == 0 {
            bail!("expected one 1-based PLE layer id, got {:?}", t.ple_layer_ids);
        }
        let ple_layer = t.ple_layer_ids[0] - 1;
        Ok(ModelDesc { cfg: t, layers, ple_layer })
    }

    pub fn n_gdn(&self) -> usize {
        self.layers.iter().filter(|k| **k == LayerKind::Gdn).count()
    }

    pub fn n_attn(&self) -> usize {
        self.layers.iter().filter(|k| **k == LayerKind::Attn).count()
    }
}
