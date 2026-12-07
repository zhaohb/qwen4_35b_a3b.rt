//! The Qwen4 tokenizer, matching `tokenization_qwen4.py`: tiktoken BPE over `tiktoken.model` with the
//! Qwen pre-tokenizer pattern, 248,044 base tokens and 276 special / reserved ids (248044..248319).
//! `encode_segment(text, allow_special)` is `Qwen4Tokenizer.tokenize_segment`: protocol segments may
//! contain special tokens, data segments never do (special-looking text is encoded as ordinary text).
//! Never use `tokenizer-compat/`: its pre-tokenizer differs and gives other ids.

pub mod chat;
pub mod pyjson;
pub mod response;

use anyhow::{Context, Result, bail};
use base64::Engine;
use std::collections::HashMap;
use std::path::Path;
use tiktoken_rs::{CoreBPE, Rank};

pub const NUM_BASE: u32 = 248_044;
pub const VOCAB: u32 = 248_320;
pub const ENDOFTEXT: u32 = 248_044;
pub const IM_START: u32 = 248_045;
pub const IM_END: u32 = 248_046;
pub const TOOL_CALL: u32 = 248_058;
pub const VISION_START: u32 = 248_053;
pub const VISION_END: u32 = 248_054;
pub const IMAGE_PAD: u32 = 248_056;
pub const TOOL_CALL_END: u32 = 248_059;
pub const THINK: u32 = 248_068;
pub const THINK_END: u32 = 248_069;
/// Ids at or above this are padding rows of the head: never sampled.
pub const FIRST_UNUSED: u32 = 248_077;

/// `Qwen4Tokenizer.pat_str`.
pub const PAT_STR: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

pub struct Tokenizer {
    bpe: CoreBPE,
    /// id -> bytes for every id (specials as their UTF-8 names).
    bytes: Vec<Vec<u8>>,
    pub specials: HashMap<String, u32>,
}

impl Tokenizer {
    /// Loads `tiktoken.model` (or, without it, the byte-level BPE vocabulary of `tokenizer.json`: id = rank, the
    /// same 248044 ranks for this model family) and `tokenizer_config.json` from the model directory.
    pub fn load(dir: &Path) -> Result<Tokenizer> {
        let mut ranks: rustc_hash::FxHashMap<Vec<u8>, Rank> = Default::default();
        let mut bytes: Vec<Vec<u8>> = vec![vec![]; VOCAB as usize];
        if !dir.join("tiktoken.model").exists() {
            Self::ranks_from_hf(dir, &mut ranks, &mut bytes)?;
        } else {
            Self::ranks_from_tiktoken(dir, &mut ranks, &mut bytes)?;
        }
        if ranks.len() != NUM_BASE as usize {
            bail!("the vocabulary has {} ranks, expected {NUM_BASE}", ranks.len());
        }
        Self::finish(dir, ranks, bytes)
    }

    /// tokenizer.json (HF byte-level BPE): vocab strings map bytes through GPT-2's byte-to-unicode table.
    fn ranks_from_hf(dir: &Path, ranks: &mut rustc_hash::FxHashMap<Vec<u8>, Rank>, bytes: &mut [Vec<u8>]) -> Result<()> {
        let tj: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer.json")).context("tokenizer.json")?)?;
        let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
        let mut cs = bs.clone();
        let mut n = 0;
        for b in 0..256u32 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let dec: HashMap<char, u8> = bs.iter().zip(&cs).map(|(&b, &c)| (char::from_u32(c).unwrap(), b as u8)).collect();
        for (tok, id) in tj["model"]["vocab"].as_object().context("tokenizer.json model.vocab")? {
            let rank = id.as_u64().context("vocab id")? as Rank;
            if rank >= NUM_BASE {
                bail!("vocab id {rank} >= {NUM_BASE}");
            }
            let b: Vec<u8> = tok.chars().map(|ch| dec.get(&ch).copied().with_context(|| format!("byte-level char {ch:?}"))).collect::<Result<_>>()?;
            bytes[rank as usize] = b.clone();
            ranks.insert(b, rank);
        }
        Ok(())
    }

    fn ranks_from_tiktoken(dir: &Path, ranks: &mut rustc_hash::FxHashMap<Vec<u8>, Rank>, bytes: &mut [Vec<u8>]) -> Result<()> {
        let text = std::fs::read_to_string(dir.join("tiktoken.model")).context("tiktoken.model")?;
        let b64 = base64::engine::general_purpose::STANDARD;
        for (lineno, line) in text.lines().enumerate() {
            if line.is_empty() {
                continue;
            }
            let (tok, rank) = line.split_once(' ').with_context(|| format!("tiktoken.model line {lineno}"))?;
            let tok = b64.decode(tok).with_context(|| format!("base64 on line {lineno}"))?;
            let rank: Rank = rank.parse()?;
            if rank >= NUM_BASE {
                bail!("rank {rank} >= {NUM_BASE}");
            }
            bytes[rank as usize] = tok.clone();
            ranks.insert(tok, rank);
        }
        Ok(())
    }

    fn finish(dir: &Path, ranks: rustc_hash::FxHashMap<Vec<u8>, Rank>, mut bytes: Vec<Vec<u8>>) -> Result<Tokenizer> {
        let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer_config.json"))?)?;
        let mut known: HashMap<u32, String> = HashMap::new();
        if let Some(m) = cfg["added_tokens_decoder"].as_object() {
            for (id, v) in m {
                known.insert(id.parse()?, v["content"].as_str().context("content")?.to_string());
            }
        }
        // HF-format directories list the special tokens in tokenizer.json's added_tokens instead
        if let Ok(text) = std::fs::read_to_string(dir.join("tokenizer.json")) {
            let tj: serde_json::Value = serde_json::from_str(&text)?;
            for t in tj["added_tokens"].as_array().into_iter().flatten() {
                if let (Some(id), Some(c)) = (t["id"].as_u64(), t["content"].as_str()) {
                    known.entry(id as u32).or_insert_with(|| c.to_string());
                }
            }
        }
        let mut specials = HashMap::new();
        let mut special_ranks: rustc_hash::FxHashMap<String, Rank> = Default::default();
        for id in NUM_BASE..VOCAB {
            let name = known.get(&id).cloned().unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            bytes[id as usize] = name.clone().into_bytes();
            special_ranks.insert(name.clone(), id);
            specials.insert(name, id);
        }
        let bpe = CoreBPE::new(ranks, special_ranks, PAT_STR)?;
        Ok(Tokenizer { bpe, bytes, specials })
    }

    /// `tokenize_segment`: allow_special=false encodes special-looking text as ordinary text.
    pub fn encode_segment(&self, text: &str, allow_special: bool) -> Vec<u32> {
        if allow_special { self.bpe.encode_with_special_tokens(text) } else { self.bpe.encode_ordinary(text) }
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        &self.bytes[id as usize]
    }

    /// Lossy decode of a whole sequence (like `Qwen4Tokenizer.decode`, errors="replace").
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut b = vec![];
        for &i in ids {
            b.extend_from_slice(self.token_bytes(i));
        }
        String::from_utf8_lossy(&b).into_owned()
    }
}

/// Streaming detokenizer: emits the longest valid UTF-8 prefix of the bytes seen so far and holds back an
/// incomplete trailing sequence (at most 3 bytes) until the next token completes it.
#[derive(Default)]
pub struct Detok {
    pending: Vec<u8>,
}

impl Detok {
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> String {
        self.pending.extend_from_slice(tok.token_bytes(id));
        self.take_valid()
    }

    fn take_valid(&mut self) -> String {
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid = e.valid_up_to();
                let rest_is_incomplete = e.error_len().is_none();
                if rest_is_incomplete {
                    let out = String::from_utf8(self.pending[..valid].to_vec()).unwrap();
                    self.pending.drain(..valid);
                    out
                } else {
                    // An invalid sequence that no further byte can fix: replace it, like errors="replace".
                    let bad = e.error_len().unwrap();
                    let mut out = String::from_utf8(self.pending[..valid].to_vec()).unwrap();
                    out.push('\u{FFFD}');
                    self.pending.drain(..valid + bad);
                    out + &self.take_valid()
                }
            }
        }
    }

    /// End of stream: whatever is left, replaced if incomplete.
    pub fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}
