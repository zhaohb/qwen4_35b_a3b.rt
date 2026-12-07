//! The tensors the engine expects for the text model, derived from the config alone. `check` compares them
//! with the checkpoint: missing tensors, wrong dtype or shape, and checkpoint tensors nobody expects
//! (the vision tower and the MTP layer are listed separately and not required in v1).

use crate::{Checkpoint, DType};
use model::{LayerKind, ModelDesc};

#[derive(Debug, Clone)]
pub struct Expected {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
}

fn e(name: String, dtype: DType, shape: &[u64]) -> Expected {
    Expected { name, dtype, shape: shape.to_vec() }
}

pub fn text_model(m: &ModelDesc) -> Vec<Expected> {
    let c = &m.cfg;
    let h = c.hidden_size as u64;
    let hc = c.hc_count as u64;
    let lr = c.hc_lowrank as u64;
    let v = c.vocab_size as u64;
    let lm = "model.language_model";
    let mut out = vec![
        e(format!("{lm}.embed_tokens.weight"), DType::BF16, &[v, h]),
        e("lm_head.weight".into(), DType::BF16, &[v, h]),
        e(format!("{lm}.hyper_connection_mixer.input_mix_weight_down.weight"), DType::BF16, &[lr, hc * h]),
        e(format!("{lm}.hyper_connection_mixer.input_mix_weight_up.weight"), DType::BF16, &[hc * h, lr]),
        e(format!("{lm}.hyper_connection_mixer.hc_norm.weight"), DType::BF16, &[hc * h]),
    ];
    let (kh, kd) = (c.linear_num_key_heads as u64, c.linear_key_head_dim as u64);
    let (vh, vd) = (c.linear_num_value_heads as u64, c.linear_value_head_dim as u64);
    let conv_ch = 2 * kh * kd + vh * vd;
    let (nh, kvh, hd) = (c.num_attention_heads as u64, c.num_key_value_heads as u64, c.head_dim as u64);
    let (ih, ikv, ihd) = (c.indexer_n_heads as u64, c.indexer_kv_heads as u64, c.indexer_head_dim as u64);
    let (ne, mi, si) = (c.num_experts as u64, c.moe_intermediate_size as u64, c.shared_expert_intermediate_size as u64);
    for (l, kind) in m.layers.iter().enumerate() {
        let p = format!("{lm}.layers.{l}");
        for blk in ["attn_hyper_connection", "mlp_hyper_connection"] {
            out.push(e(format!("{p}.{blk}.input_mix_weight_down.weight"), DType::BF16, &[lr, hc * h]));
            out.push(e(format!("{p}.{blk}.input_mix_weight_up.weight"), DType::BF16, &[hc * h, lr]));
            out.push(e(format!("{p}.{blk}.block_inject_weight.weight"), DType::BF16, &[hc, hc * h]));
            out.push(e(format!("{p}.{blk}.hc_norm.weight"), DType::BF16, &[hc * h]));
        }
        match kind {
            LayerKind::Gdn => {
                let a = format!("{p}.linear_attn");
                out.push(e(format!("{a}.in_proj_qkv.weight"), DType::BF16, &[conv_ch, h]));
                out.push(e(format!("{a}.in_proj_z.weight"), DType::BF16, &[vh * vd, h]));
                out.push(e(format!("{a}.in_proj_a.weight"), DType::BF16, &[vh, h]));
                out.push(e(format!("{a}.in_proj_b.weight"), DType::BF16, &[vh, h]));
                out.push(e(format!("{a}.out_proj.weight"), DType::BF16, &[h, vh * vd]));
                out.push(e(format!("{a}.conv1d.weight"), DType::BF16, &[conv_ch, 1, c.linear_conv_kernel_dim as u64]));
                out.push(e(format!("{a}.A_log"), DType::BF16, &[vh]));
                out.push(e(format!("{a}.dt_bias"), DType::BF16, &[vh]));
                out.push(e(format!("{a}.norm.weight"), DType::BF16, &[vd]));
            }
            LayerKind::Attn => {
                let a = format!("{p}.self_attn");
                out.push(e(format!("{a}.q_proj.weight"), DType::BF16, &[2 * nh * hd, h]));
                out.push(e(format!("{a}.k_proj.weight"), DType::BF16, &[kvh * hd, h]));
                out.push(e(format!("{a}.v_proj.weight"), DType::BF16, &[kvh * hd, h]));
                out.push(e(format!("{a}.o_proj.weight"), DType::BF16, &[h, nh * hd]));
                out.push(e(format!("{a}.q_norm.weight"), DType::BF16, &[hd]));
                out.push(e(format!("{a}.k_norm.weight"), DType::BF16, &[hd]));
                out.push(e(format!("{a}.indexer.index_qk_proj.weight"), DType::BF16, &[(ih + ikv) * ihd, h]));
                out.push(e(format!("{a}.indexer.q_layernorm.weight"), DType::BF16, &[ihd]));
                out.push(e(format!("{a}.indexer.k_layernorm.weight"), DType::BF16, &[ihd]));
            }
        }
        let mlp = format!("{p}.mlp");
        out.push(e(format!("{mlp}.gate.weight"), DType::BF16, &[ne, h]));
        out.push(e(format!("{mlp}.shared_expert.gate_proj.weight"), DType::BF16, &[si, h]));
        out.push(e(format!("{mlp}.shared_expert.up_proj.weight"), DType::BF16, &[si, h]));
        out.push(e(format!("{mlp}.shared_expert.down_proj.weight"), DType::BF16, &[h, si]));
        out.push(e(format!("{mlp}.shared_expert_gate.weight"), DType::BF16, &[1, h]));
        for x in 0..ne {
            let q = format!("{mlp}.experts.{x}");
            for proj in ["gate_proj", "up_proj"] {
                out.push(e(format!("{q}.{proj}.weight"), DType::F8E4M3, &[mi, h]));
                out.push(e(format!("{q}.{proj}.weight_scale"), DType::U8, &[mi, h / 32]));
            }
            out.push(e(format!("{q}.down_proj.weight"), DType::F8E4M3, &[h, mi]));
            out.push(e(format!("{q}.down_proj.weight_scale"), DType::U8, &[h, mi / 32]));
        }
        if l as u32 == m.ple_layer {
            let q = format!("{p}.ple");
            let pe = c.ple_embed_dim as u64;
            let heads = (c.ngram_size as u64 - 1) * c.heads_per_ngram as u64;
            let ch = hc * h;
            out.push(e(format!("{q}.conv1d.weight"), DType::BF16, &[ch, 1, c.ple_conv_kernel_size as u64]));
            out.push(e(format!("{q}.key_proj.weight"), DType::BF16, &[ch, pe]));
            out.push(e(format!("{q}.value_proj.weight"), DType::BF16, &[h, pe]));
            for n in ["norm_conv", "norm_key", "norm_query"] {
                out.push(e(format!("{q}.{n}.weight"), DType::BF16, &[ch]));
            }
            out.push(e(format!("{q}.ple_embedding.layer_multipliers"), DType::I64, &[c.ngram_size as u64]));
            out.push(e(format!("{q}.ple_embedding.ngram_heads_offsets"), DType::I64, &[heads]));
            out.push(e(format!("{q}.ple_embedding.ngram_heads_vocab_sizes"), DType::I64, &[heads]));
            for s in 0..c.split_ngram_parts as u64 {
                // Row count per shard is read from the file (it follows from the prime table sizes).
                out.push(e(format!("{q}.ple_embedding.ngram_embedding.shard_{s}.weight"), DType::F8E4M3, &[0, pe / c.split_ngram_parts as u64 * 8]));
                out.push(e(format!("{q}.ple_embedding.ngram_embedding.shard_{s}.weight_scale"), DType::U8, &[0, pe / c.split_ngram_parts as u64 * 8 / 32]));
            }
        }
    }
    out
}

#[derive(Debug, Default)]
pub struct Report {
    pub expected: usize,
    pub missing: Vec<String>,
    pub mismatched: Vec<String>,
    pub unexpected: Vec<String>,
    pub ignored_mtp_vision: usize,
}

/// A 0 in an expected shape matches any size (rows that only the file knows).
pub fn check(m: &ModelDesc, ck: &Checkpoint) -> Report {
    let exp = text_model(m);
    let mut r = Report { expected: exp.len(), ..Default::default() };
    let mut seen = std::collections::HashSet::new();
    for x in &exp {
        seen.insert(x.name.clone());
        match ck.tensors.get(&x.name) {
            None => r.missing.push(x.name.clone()),
            Some(t) => {
                let shape_ok = t.shape.len() == x.shape.len() && t.shape.iter().zip(&x.shape).all(|(a, b)| *b == 0 || a == b);
                if t.dtype != x.dtype || !shape_ok {
                    r.mismatched.push(format!("{}: file {:?} {:?}, expected {:?} {:?}", x.name, t.dtype, t.shape, x.dtype, x.shape));
                }
            }
        }
    }
    for name in ck.tensors.keys() {
        if seen.contains(name) {
            continue;
        }
        if name.starts_with("mtp.") || name.starts_with("model.visual") {
            r.ignored_mtp_vision += 1;
        } else {
            r.unexpected.push(name.clone());
        }
    }
    r.missing.sort();
    r.mismatched.sort();
    r.unexpected.sort();
    r
}
