//! NLLB-200 Distilled 600M (M2M100) Encoder-Decoder (`plan/04`, section 1).
//!
//! Architecture: `Pre-LayerNorm`, `ReLU` FFN (`qhs_asm_kernels::relu_f32`),
//! sinusoidal positional embeddings, `Q4_K`/`Q8_0`/`F32` projections, and
//! KV-cached autoregressive decoding.

use qhs_asm_kernels::{layernorm_f32, relu_f32, softmax_inplace};
use qhs_asr::gguf::{GgufFile, GgufValue};
use qhs_asr::model::LinearWeight;
use qhs_core::NllbLangCode;

use crate::error::{Result, TranslateError};
use crate::tokenizer::NllbTokenizer;

/// M2M100 / NLLB-200 hyperparameters parsed from GGUF metadata.
#[derive(Debug, Clone)]
pub struct NllbConfig {
    pub d_model: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    pub n_enc_layers: usize,
    pub n_dec_layers: usize,
    pub n_vocab: usize,
    pub max_pos: usize,
    pub scale_embedding: bool,
}

impl NllbConfig {
    /// Parses NLLB-200 config from GGUF metadata, defaulting to `nllb-200-distilled-600M`.
    #[must_use]
    pub fn from_gguf(gguf: &GgufFile) -> Self {
        let get_u = |keys: &[&str], def: usize| -> usize {
            keys.iter()
                .find_map(|k| gguf.metadata.get(*k).and_then(GgufValue::as_usize))
                .unwrap_or(def)
        };
        Self {
            d_model: get_u(&["nllb.d_model", "m2m100.embedding_length"], 1024),
            d_ff: get_u(&["nllb.d_ff", "m2m100.feed_forward_length"], 4096),
            n_heads: get_u(&["nllb.n_heads", "m2m100.attention.head_count"], 16),
            n_enc_layers: get_u(&["nllb.enc_layers", "m2m100.encoder_layers"], 12),
            n_dec_layers: get_u(&["nllb.dec_layers", "m2m100.decoder_layers"], 12),
            n_vocab: get_u(&["nllb.vocab_size", "m2m100.vocab_size"], 256_206),
            max_pos: get_u(&["nllb.max_pos", "m2m100.context_length"], 1024),
            scale_embedding: true,
        }
    }
}

struct NllbEncoderLayer {
    self_ln_w: Vec<f32>,
    self_ln_b: Vec<f32>,
    q_w: LinearWeight,
    q_b: Vec<f32>,
    k_w: LinearWeight,
    k_b: Vec<f32>,
    v_w: LinearWeight,
    v_b: Vec<f32>,
    out_w: LinearWeight,
    out_b: Vec<f32>,
    ffn_ln_w: Vec<f32>,
    ffn_ln_b: Vec<f32>,
    fc1_w: LinearWeight,
    fc1_b: Vec<f32>,
    fc2_w: LinearWeight,
    fc2_b: Vec<f32>,
}

struct NllbDecoderLayer {
    self_ln_w: Vec<f32>,
    self_ln_b: Vec<f32>,
    q_w: LinearWeight,
    q_b: Vec<f32>,
    k_w: LinearWeight,
    k_b: Vec<f32>,
    v_w: LinearWeight,
    v_b: Vec<f32>,
    out_w: LinearWeight,
    out_b: Vec<f32>,
    cross_ln_w: Vec<f32>,
    cross_ln_b: Vec<f32>,
    cross_q_w: LinearWeight,
    cross_q_b: Vec<f32>,
    cross_k_w: LinearWeight,
    cross_k_b: Vec<f32>,
    cross_v_w: LinearWeight,
    cross_v_b: Vec<f32>,
    cross_out_w: LinearWeight,
    cross_out_b: Vec<f32>,
    ffn_ln_w: Vec<f32>,
    ffn_ln_b: Vec<f32>,
    fc1_w: LinearWeight,
    fc1_b: Vec<f32>,
    fc2_w: LinearWeight,
    fc2_b: Vec<f32>,
}

/// Loaded NLLB-200 GGUF model ready for batch translation.
pub struct NllbModel {
    pub config: NllbConfig,
    pub tokenizer: NllbTokenizer,
    shared_emb: Vec<f32>,
    sinusoidal_pos: Vec<f32>,
    enc_layers: Vec<NllbEncoderLayer>,
    enc_ln_w: Vec<f32>,
    enc_ln_b: Vec<f32>,
    dec_layers: Vec<NllbDecoderLayer>,
    dec_ln_w: Vec<f32>,
    dec_ln_b: Vec<f32>,
    lm_head: LinearWeight,
}

impl NllbModel {
    /// Loads an NLLB-200 GGUF v3 model.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let cfg = NllbConfig::from_gguf(gguf);
        let vocab = gguf.tokenizer_vocab()?;
        let scores = match gguf.metadata.get("tokenizer.ggml.scores") {
            Some(GgufValue::Array(arr)) => {
                let mut sc = Vec::with_capacity(arr.len());
                for item in arr {
                    if let GgufValue::F32(v) = *item {
                        sc.push(v);
                    } else {
                        sc.push(0.0);
                    }
                }
                Some(sc)
            }
            _ => None,
        };
        let tokenizer = NllbTokenizer::from_vocab(vocab, scores)?;
        let d = cfg.d_model;
        let ff = cfg.d_ff;
        if cfg.n_heads == 0
            || d == 0
            || ff == 0
            || !d.is_multiple_of(cfg.n_heads)
            || cfg.n_vocab == 0
            || cfg.max_pos == 0
        {
            return Err(TranslateError::Model(qhs_asr::AsrError::InvalidGguf(
                "invalid NLLB dimensions or zero/non-divisible head count".to_owned(),
            )));
        }

        let shared_emb = gguf.read_tensor_f32("model.shared.weight")?;
        if shared_emb.len() != cfg.n_vocab * d {
            return Err(TranslateError::Model(qhs_asr::AsrError::InvalidGguf(
                format!(
                    "model.shared.weight length {} != expected {}",
                    shared_emb.len(),
                    cfg.n_vocab * d
                ),
            )));
        }
        let lm_head = LinearWeight::load(gguf, "model.shared.weight", cfg.n_vocab, d)?;
        let enc_ln_w = gguf.read_tensor_f32("encoder.layer_norm.weight")?;
        let enc_ln_b = gguf.read_tensor_f32("encoder.layer_norm.bias")?;
        let dec_ln_w = gguf.read_tensor_f32("decoder.layer_norm.weight")?;
        let dec_ln_b = gguf.read_tensor_f32("decoder.layer_norm.bias")?;
        if enc_ln_w.len() != d || enc_ln_b.len() != d || dec_ln_w.len() != d || dec_ln_b.len() != d
        {
            return Err(TranslateError::Model(qhs_asr::AsrError::InvalidGguf(
                "NLLB layer_norm tensor length mismatch".to_owned(),
            )));
        }

        let mut enc_layers = Vec::with_capacity(cfg.n_enc_layers);
        for l in 0..cfg.n_enc_layers {
            let p = format!("encoder.layers.{l}");
            enc_layers.push(NllbEncoderLayer {
                self_ln_w: gguf.read_tensor_f32(&format!("{p}.self_attn_layer_norm.weight"))?,
                self_ln_b: gguf.read_tensor_f32(&format!("{p}.self_attn_layer_norm.bias"))?,
                q_w: LinearWeight::load(gguf, &format!("{p}.self_attn.q_proj.weight"), d, d)?,
                q_b: gguf.read_tensor_f32(&format!("{p}.self_attn.q_proj.bias"))?,
                k_w: LinearWeight::load(gguf, &format!("{p}.self_attn.k_proj.weight"), d, d)?,
                k_b: gguf.read_tensor_f32(&format!("{p}.self_attn.k_proj.bias"))?,
                v_w: LinearWeight::load(gguf, &format!("{p}.self_attn.v_proj.weight"), d, d)?,
                v_b: gguf.read_tensor_f32(&format!("{p}.self_attn.v_proj.bias"))?,
                out_w: LinearWeight::load(gguf, &format!("{p}.self_attn.out_proj.weight"), d, d)?,
                out_b: gguf.read_tensor_f32(&format!("{p}.self_attn.out_proj.bias"))?,
                ffn_ln_w: gguf.read_tensor_f32(&format!("{p}.final_layer_norm.weight"))?,
                ffn_ln_b: gguf.read_tensor_f32(&format!("{p}.final_layer_norm.bias"))?,
                fc1_w: LinearWeight::load(gguf, &format!("{p}.fc1.weight"), ff, d)?,
                fc1_b: gguf.read_tensor_f32(&format!("{p}.fc1.bias"))?,
                fc2_w: LinearWeight::load(gguf, &format!("{p}.fc2.weight"), d, ff)?,
                fc2_b: gguf.read_tensor_f32(&format!("{p}.fc2.bias"))?,
            });
        }

        let mut dec_layers = Vec::with_capacity(cfg.n_dec_layers);
        for l in 0..cfg.n_dec_layers {
            let p = format!("decoder.layers.{l}");
            dec_layers.push(NllbDecoderLayer {
                self_ln_w: gguf.read_tensor_f32(&format!("{p}.self_attn_layer_norm.weight"))?,
                self_ln_b: gguf.read_tensor_f32(&format!("{p}.self_attn_layer_norm.bias"))?,
                q_w: LinearWeight::load(gguf, &format!("{p}.self_attn.q_proj.weight"), d, d)?,
                q_b: gguf.read_tensor_f32(&format!("{p}.self_attn.q_proj.bias"))?,
                k_w: LinearWeight::load(gguf, &format!("{p}.self_attn.k_proj.weight"), d, d)?,
                k_b: gguf.read_tensor_f32(&format!("{p}.self_attn.k_proj.bias"))?,
                v_w: LinearWeight::load(gguf, &format!("{p}.self_attn.v_proj.weight"), d, d)?,
                v_b: gguf.read_tensor_f32(&format!("{p}.self_attn.v_proj.bias"))?,
                out_w: LinearWeight::load(gguf, &format!("{p}.self_attn.out_proj.weight"), d, d)?,
                out_b: gguf.read_tensor_f32(&format!("{p}.self_attn.out_proj.bias"))?,
                cross_ln_w: gguf.read_tensor_f32(&format!("{p}.encoder_attn_layer_norm.weight"))?,
                cross_ln_b: gguf.read_tensor_f32(&format!("{p}.encoder_attn_layer_norm.bias"))?,
                cross_q_w: LinearWeight::load(
                    gguf,
                    &format!("{p}.encoder_attn.q_proj.weight"),
                    d,
                    d,
                )?,
                cross_q_b: gguf.read_tensor_f32(&format!("{p}.encoder_attn.q_proj.bias"))?,
                cross_k_w: LinearWeight::load(
                    gguf,
                    &format!("{p}.encoder_attn.k_proj.weight"),
                    d,
                    d,
                )?,
                cross_k_b: gguf.read_tensor_f32(&format!("{p}.encoder_attn.k_proj.bias"))?,
                cross_v_w: LinearWeight::load(
                    gguf,
                    &format!("{p}.encoder_attn.v_proj.weight"),
                    d,
                    d,
                )?,
                cross_v_b: gguf.read_tensor_f32(&format!("{p}.encoder_attn.v_proj.bias"))?,
                cross_out_w: LinearWeight::load(
                    gguf,
                    &format!("{p}.encoder_attn.out_proj.weight"),
                    d,
                    d,
                )?,
                cross_out_b: gguf.read_tensor_f32(&format!("{p}.encoder_attn.out_proj.bias"))?,
                ffn_ln_w: gguf.read_tensor_f32(&format!("{p}.final_layer_norm.weight"))?,
                ffn_ln_b: gguf.read_tensor_f32(&format!("{p}.final_layer_norm.bias"))?,
                fc1_w: LinearWeight::load(gguf, &format!("{p}.fc1.weight"), ff, d)?,
                fc1_b: gguf.read_tensor_f32(&format!("{p}.fc1.bias"))?,
                fc2_w: LinearWeight::load(gguf, &format!("{p}.fc2.weight"), d, ff)?,
                fc2_b: gguf.read_tensor_f32(&format!("{p}.fc2.bias"))?,
            });
        }

        let sinusoidal_pos = build_sinusoidal_positions(cfg.max_pos, d);
        Ok(Self {
            config: cfg,
            tokenizer,
            shared_emb,
            sinusoidal_pos,
            enc_layers,
            enc_ln_w,
            enc_ln_b,
            dec_layers,
            dec_ln_w,
            dec_ln_b,
            lm_head,
        })
    }

    /// Translates `text` from `src_lang` to `tgt_lang` via greedy KV-cached decoding.
    pub fn translate(
        &self,
        text: &str,
        src_lang: NllbLangCode,
        tgt_lang: NllbLangCode,
    ) -> Result<String> {
        let src_ids = self.tokenizer.encode(text, src_lang);
        let tgt_lang_id = self.tokenizer.lang_token_id(tgt_lang).ok_or_else(|| {
            TranslateError::Tokenizer(format!("missing NLLB tag `{}`", tgt_lang.as_str()))
        })?;

        let enc_out = self.encode(&src_ids);
        let t_enc = src_ids.len();
        let cross_kv: Vec<(Vec<f32>, Vec<f32>)> = self
            .dec_layers
            .iter()
            .map(|l| {
                let k = l.cross_k_w.matmul(&enc_out, t_enc, Some(&l.cross_k_b));
                let v = l.cross_v_w.matmul(&enc_out, t_enc, Some(&l.cross_v_b));
                (k, v)
            })
            .collect();

        let prompt = [self.tokenizer.eos_id, tgt_lang_id];
        let mut self_k = vec![Vec::new(); self.dec_layers.len()];
        let mut self_v = vec![Vec::new(); self.dec_layers.len()];

        let mut last_logits = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            last_logits = self.decoder_step(tok, pos, t_enc, &mut self_k, &mut self_v, &cross_kv);
        }

        let max_len =
            (src_ids.len() * 3 + 16).min(self.config.max_pos.saturating_sub(prompt.len()));
        let mut out_ids = Vec::new();
        for step in 0..max_len {
            let next_id = argmax(&last_logits);
            if next_id == self.tokenizer.eos_id {
                break;
            }
            out_ids.push(next_id);
            let pos = prompt.len() + step;
            last_logits =
                self.decoder_step(next_id, pos, t_enc, &mut self_k, &mut self_v, &cross_kv);
        }

        Ok(self.tokenizer.decode(&out_ids))
    }

    fn embed_tokens(&self, ids: &[u32], offset: usize) -> Vec<f32> {
        let d = self.config.d_model;
        let scale = if self.config.scale_embedding {
            (d as f32).sqrt()
        } else {
            1.0
        };
        let mut x = vec![0.0f32; ids.len() * d];
        for (t, &id) in ids.iter().enumerate() {
            let tok_off = (id as usize) * d;
            // M2M100 sinusoidal offset = pos + 2 (padding_idx = 1)
            let pos_idx = (t + offset + 2).min(self.config.max_pos.saturating_sub(1));
            let pos_off = pos_idx * d;
            for c in 0..d {
                x[t * d + c] =
                    self.shared_emb[tok_off + c] * scale + self.sinusoidal_pos[pos_off + c];
            }
        }
        x
    }

    fn encode(&self, ids: &[u32]) -> Vec<f32> {
        let d = self.config.d_model;
        let t = ids.len();
        let mut h = self.embed_tokens(ids, 0);

        for blk in &self.enc_layers {
            let mut norm = h.clone();
            for i in 0..t {
                layernorm_f32(
                    &mut norm[i * d..(i + 1) * d],
                    &blk.self_ln_w,
                    &blk.self_ln_b,
                    1e-5,
                );
            }
            let q = blk.q_w.matmul(&norm, t, Some(&blk.q_b));
            let k = blk.k_w.matmul(&norm, t, Some(&blk.k_b));
            let v = blk.v_w.matmul(&norm, t, Some(&blk.v_b));
            let attn = mha(&q, &k, &v, t, t, self.config.n_heads, d);
            let proj = blk.out_w.matmul(&attn, t, Some(&blk.out_b));
            for i in 0..h.len() {
                h[i] += proj[i];
            }

            let mut ffn_in = h.clone();
            for i in 0..t {
                layernorm_f32(
                    &mut ffn_in[i * d..(i + 1) * d],
                    &blk.ffn_ln_w,
                    &blk.ffn_ln_b,
                    1e-5,
                );
            }
            let mut fc1 = blk.fc1_w.matmul(&ffn_in, t, Some(&blk.fc1_b));
            relu_f32(&mut fc1);
            let fc2 = blk.fc2_w.matmul(&fc1, t, Some(&blk.fc2_b));
            for i in 0..h.len() {
                h[i] += fc2[i];
            }
        }

        for i in 0..t {
            layernorm_f32(
                &mut h[i * d..(i + 1) * d],
                &self.enc_ln_w,
                &self.enc_ln_b,
                1e-5,
            );
        }
        h
    }

    fn decoder_step(
        &self,
        token: u32,
        pos: usize,
        t_enc: usize,
        self_k: &mut [Vec<f32>],
        self_v: &mut [Vec<f32>],
        cross_kv: &[(Vec<f32>, Vec<f32>)],
    ) -> Vec<f32> {
        let d = self.config.d_model;
        let mut x = self.embed_tokens(&[token], pos);

        for (l, blk) in self.dec_layers.iter().enumerate() {
            let mut norm = x.clone();
            layernorm_f32(&mut norm, &blk.self_ln_w, &blk.self_ln_b, 1e-5);
            let q = blk.q_w.matmul(&norm, 1, Some(&blk.q_b));
            let k = blk.k_w.matmul(&norm, 1, Some(&blk.k_b));
            let v = blk.v_w.matmul(&norm, 1, Some(&blk.v_b));
            self_k[l].extend_from_slice(&k);
            self_v[l].extend_from_slice(&v);
            let t_self = self_k[l].len() / d;
            let attn = mha(
                &q,
                &self_k[l],
                &self_v[l],
                1,
                t_self,
                self.config.n_heads,
                d,
            );
            let proj = blk.out_w.matmul(&attn, 1, Some(&blk.out_b));
            for i in 0..d {
                x[i] += proj[i];
            }

            let mut cnorm = x.clone();
            layernorm_f32(&mut cnorm, &blk.cross_ln_w, &blk.cross_ln_b, 1e-5);
            let cq = blk.cross_q_w.matmul(&cnorm, 1, Some(&blk.cross_q_b));
            let cattn = mha(
                &cq,
                &cross_kv[l].0,
                &cross_kv[l].1,
                1,
                t_enc,
                self.config.n_heads,
                d,
            );
            let cproj = blk.cross_out_w.matmul(&cattn, 1, Some(&blk.cross_out_b));
            for i in 0..d {
                x[i] += cproj[i];
            }

            let mut fnorm = x.clone();
            layernorm_f32(&mut fnorm, &blk.ffn_ln_w, &blk.ffn_ln_b, 1e-5);
            let mut fc1 = blk.fc1_w.matmul(&fnorm, 1, Some(&blk.fc1_b));
            relu_f32(&mut fc1);
            let fc2 = blk.fc2_w.matmul(&fc1, 1, Some(&blk.fc2_b));
            for i in 0..d {
                x[i] += fc2[i];
            }
        }

        layernorm_f32(&mut x, &self.dec_ln_w, &self.dec_ln_b, 1e-5);
        self.lm_head.matmul(&x, 1, None)
    }
}

fn build_sinusoidal_positions(max_pos: usize, d_model: usize) -> Vec<f32> {
    let half = d_model / 2;
    let mut out = vec![0.0f32; max_pos * d_model];
    let log_scale = (10_000.0f64).ln() / (half.saturating_sub(1).max(1) as f64);
    for pos in 0..max_pos {
        for i in 0..half {
            let angle = (pos as f64) * (-log_scale * i as f64).exp();
            out[pos * d_model + i] = angle.sin() as f32;
            out[pos * d_model + half + i] = angle.cos() as f32;
        }
    }
    out
}

fn mha(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tq: usize,
    tk: usize,
    n_heads: usize,
    d: usize,
) -> Vec<f32> {
    let hd = d / n_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0f32; tq * d];
    let mut scores = vec![0.0f32; tk];
    for h in 0..n_heads {
        let off = h * hd;
        for i in 0..tq {
            let qs = &q[i * d + off..i * d + off + hd];
            for j in 0..tk {
                let ks = &k[j * d + off..j * d + off + hd];
                let mut dot = 0.0f32;
                for c in 0..hd {
                    dot += qs[c] * ks[c];
                }
                scores[j] = dot * scale;
            }
            softmax_inplace(&mut scores);
            let os = &mut out[i * d + off..i * d + off + hd];
            for j in 0..tk {
                let w = scores[j];
                let vs = &v[j * d + off..j * d + off + hd];
                for c in 0..hd {
                    os[c] += w * vs[c];
                }
            }
        }
    }
    out
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}
