//! Whisper Encoder & KV-Cached Autoregressive Decoder (`plan/03`, section 3).

use qhs_asm_kernels::{
    BlockQ4_K, BlockQ8_0, QK8_0, f32_to_f16, gelu_f32, gemm_q4_k_q8_0, gemm_q8_0_q8_0,
    layernorm_f32, softmax_inplace,
};
use qhs_core::Iso639_1;

use crate::dtw::{ENCODER_FRAME_MS, MAX_ENCODER_FRAMES, TokenAttention, align_words_dtw};
use crate::error::{AsrError, Result};
use crate::gguf::{GgmlType, GgufFile, WhisperConfig};
use crate::guards::{GuardVerdict, TEMPERATURE_LADDER, evaluate_guards};
use crate::mel::{WHISPER_N_FRAMES, WhisperMelExtractor};
use crate::tokenizer::WhisperTokenizer;

/// Linear projection weight stored either quantized (`Q8_0` / `Q4_K`) or dense `F32`.
#[derive(Debug, Clone)]
pub enum LinearWeight {
    F32 {
        out_features: usize,
        in_features: usize,
        data: Vec<f32>,
    },
    Q8_0 {
        out_features: usize,
        in_features: usize,
        blocks: Vec<BlockQ8_0>,
    },
    Q4K {
        out_features: usize,
        in_features: usize,
        blocks: Vec<BlockQ4_K>,
    },
}

impl LinearWeight {
    /// Loads a 2D weight tensor `[out_features, in_features]` in its native quantized or dense format.
    pub fn load(
        gguf: &GgufFile,
        name: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self> {
        let info = gguf
            .tensors
            .get(name)
            .ok_or_else(|| AsrError::MissingModelComponent(name.to_owned()))?;
        let expected = out_features
            .checked_mul(in_features)
            .ok_or_else(|| AsrError::InvalidGguf(format!("tensor `{name}` dimension overflow")))?;
        if info.n_elems != expected {
            return Err(AsrError::InvalidGguf(format!(
                "tensor `{name}` element count {} does not match [{out_features}, {in_features}]",
                info.n_elems
            )));
        }
        match info.ty {
            GgmlType::Q8_0 => Ok(Self::Q8_0 {
                out_features,
                in_features,
                blocks: gguf.read_tensor_q8_0(name)?,
            }),
            GgmlType::Q4_K => Ok(Self::Q4K {
                out_features,
                in_features,
                blocks: gguf.read_tensor_q4_k(name)?,
            }),
            GgmlType::F32 | GgmlType::F16 | GgmlType::Q4_0 => Ok(Self::F32 {
                out_features,
                in_features,
                data: gguf.read_tensor_f32(name)?,
            }),
        }
    }

    /// Computes `C[m, out_features] = A[m, in_features] · W^T + bias?`.
    pub fn matmul(&self, a: &[f32], m: usize, bias: Option<&[f32]>) -> Vec<f32> {
        let (out_f, in_f) = match self {
            Self::F32 {
                out_features,
                in_features,
                ..
            }
            | Self::Q8_0 {
                out_features,
                in_features,
                ..
            }
            | Self::Q4K {
                out_features,
                in_features,
                ..
            } => (*out_features, *in_features),
        };
        let mut c = vec![0.0f32; m * out_f];
        match self {
            Self::F32 { data, .. } => {
                for row in 0..m {
                    let a_row = &a[row * in_f..(row + 1) * in_f];
                    for col in 0..out_f {
                        let w_row = &data[col * in_f..(col + 1) * in_f];
                        let mut acc = 0.0f32;
                        for k in 0..in_f {
                            acc += a_row[k] * w_row[k];
                        }
                        c[row * out_f + col] = acc;
                    }
                }
            }
            Self::Q8_0 { blocks, .. } => {
                let a_q8 = quantize_rows_q8_0(a, m, in_f);
                gemm_q8_0_q8_0(&a_q8, blocks, m, out_f, in_f, &mut c);
            }
            Self::Q4K { blocks, .. } => {
                let a_q8 = quantize_rows_q8_0(a, m, in_f);
                gemm_q4_k_q8_0(&a_q8, blocks, m, out_f, in_f, &mut c);
            }
        }
        if let Some(b) = bias {
            for row in 0..m {
                for col in 0..out_f {
                    c[row * out_f + col] += b[col];
                }
            }
        }
        c
    }
}

/// Quantizes `m` rows of `k` `f32`s into `BlockQ8_0` blocks (zero-padding tail if needed).
fn quantize_rows_q8_0(a: &[f32], m: usize, k: usize) -> Vec<BlockQ8_0> {
    let blocks_per_row = k.div_ceil(QK8_0);
    let mut out = Vec::with_capacity(m * blocks_per_row);
    for row in 0..m {
        let slice = &a[row * k..(row + 1) * k];
        for blk in 0..blocks_per_row {
            let start = blk * QK8_0;
            let end = (start + QK8_0).min(k);
            let mut max_abs = 0.0f32;
            for &v in &slice[start..end] {
                max_abs = max_abs.max(v.abs());
            }
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            let mut qs = [0i8; QK8_0];
            for (i, &v) in slice[start..end].iter().enumerate() {
                qs[i] = (v * inv).round().clamp(-127.0, 127.0) as i8;
            }
            out.push(BlockQ8_0 {
                d: f32_to_f16(scale),
                qs,
            });
        }
    }
    out
}

/// Whisper encoder block weights.
struct EncoderBlock {
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    q_w: LinearWeight,
    q_b: Vec<f32>,
    k_w: LinearWeight,
    v_w: LinearWeight,
    v_b: Vec<f32>,
    out_w: LinearWeight,
    out_b: Vec<f32>,
    mlp_ln_w: Vec<f32>,
    mlp_ln_b: Vec<f32>,
    fc1_w: LinearWeight,
    fc1_b: Vec<f32>,
    fc2_w: LinearWeight,
    fc2_b: Vec<f32>,
}

/// Whisper decoder block weights.
struct DecoderBlock {
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    q_w: LinearWeight,
    q_b: Vec<f32>,
    k_w: LinearWeight,
    v_w: LinearWeight,
    v_b: Vec<f32>,
    out_w: LinearWeight,
    out_b: Vec<f32>,
    cross_ln_w: Vec<f32>,
    cross_ln_b: Vec<f32>,
    cross_q_w: LinearWeight,
    cross_q_b: Vec<f32>,
    cross_k_w: LinearWeight,
    cross_v_w: LinearWeight,
    cross_v_b: Vec<f32>,
    cross_out_w: LinearWeight,
    cross_out_b: Vec<f32>,
    mlp_ln_w: Vec<f32>,
    mlp_ln_b: Vec<f32>,
    fc1_w: LinearWeight,
    fc1_b: Vec<f32>,
    fc2_w: LinearWeight,
    fc2_b: Vec<f32>,
}

/// Loaded Whisper model ready for parallel chunk transcription.
pub struct WhisperModel {
    pub config: WhisperConfig,
    pub tokenizer: WhisperTokenizer,
    mel_extractor: WhisperMelExtractor,
    conv1_w: Vec<f32>,
    conv1_b: Vec<f32>,
    conv2_w: Vec<f32>,
    conv2_b: Vec<f32>,
    enc_pos_emb: Vec<f32>,
    enc_blocks: Vec<EncoderBlock>,
    enc_ln_w: Vec<f32>,
    enc_ln_b: Vec<f32>,
    dec_tok_emb: Vec<f32>,
    dec_pos_emb: Vec<f32>,
    dec_blocks: Vec<DecoderBlock>,
    dec_ln_w: Vec<f32>,
    dec_ln_b: Vec<f32>,
    lm_head: LinearWeight,
}

/// Per-chunk transcription result produced by [`WhisperModel::transcribe_chunk`].
#[derive(Debug, Clone)]
pub struct ChunkDecodeOutput {
    pub detected_lang: Iso639_1,
    pub lang_prob: f32,
    pub text: String,
    pub words: Vec<qhs_core::contracts::WordSpan>,
    pub no_speech_prob: f32,
    pub avg_logprob: f32,
    pub suppressed: bool,
}

impl WhisperModel {
    /// Loads a Whisper GGUF v3 model from disk or memory.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let cfg = gguf.config.clone();
        let tokenizer = WhisperTokenizer::from_vocab(gguf.tokenizer_vocab()?)?;
        let d_enc = cfg.n_audio_state;
        let d_dec = cfg.n_text_state;
        if cfg.n_audio_head == 0
            || cfg.n_text_head == 0
            || d_enc == 0
            || d_dec == 0
            || !d_enc.is_multiple_of(cfg.n_audio_head)
            || !d_dec.is_multiple_of(cfg.n_text_head)
            || cfg.n_audio_ctx == 0
            || cfg.n_text_ctx == 0
            || cfg.n_vocab == 0
        {
            return Err(AsrError::InvalidGguf(
                "invalid Whisper dimensions or zero/non-divisible head count".to_owned(),
            ));
        }

        let check_len = |name: &str, v: &[f32], expected: usize| -> Result<()> {
            if v.len() != expected {
                return Err(AsrError::InvalidGguf(format!(
                    "tensor `{name}` length {} != expected {expected}",
                    v.len()
                )));
            }
            Ok(())
        };

        let conv1_w = gguf.read_tensor_f32("encoder.conv1.weight")?;
        check_len("encoder.conv1.weight", &conv1_w, d_enc * cfg.n_mels * 3)?;
        let conv1_b = gguf.read_tensor_f32("encoder.conv1.bias")?;
        check_len("encoder.conv1.bias", &conv1_b, d_enc)?;
        let conv2_w = gguf.read_tensor_f32("encoder.conv2.weight")?;
        check_len("encoder.conv2.weight", &conv2_w, d_enc * d_enc * 3)?;
        let conv2_b = gguf.read_tensor_f32("encoder.conv2.bias")?;
        check_len("encoder.conv2.bias", &conv2_b, d_enc)?;
        let enc_pos_emb = gguf.read_tensor_f32("encoder.positional_embedding")?;
        check_len(
            "encoder.positional_embedding",
            &enc_pos_emb,
            cfg.n_audio_ctx * d_enc,
        )?;
        let enc_ln_w = gguf.read_tensor_f32("encoder.ln_post.weight")?;
        check_len("encoder.ln_post.weight", &enc_ln_w, d_enc)?;
        let enc_ln_b = gguf.read_tensor_f32("encoder.ln_post.bias")?;
        check_len("encoder.ln_post.bias", &enc_ln_b, d_enc)?;

        let mut enc_blocks = Vec::with_capacity(cfg.n_audio_layer);
        for l in 0..cfg.n_audio_layer {
            let p = format!("encoder.blocks.{l}");
            enc_blocks.push(EncoderBlock {
                attn_ln_w: gguf.read_tensor_f32(&format!("{p}.attn_ln.weight"))?,
                attn_ln_b: gguf.read_tensor_f32(&format!("{p}.attn_ln.bias"))?,
                q_w: LinearWeight::load(gguf, &format!("{p}.attn.query.weight"), d_enc, d_enc)?,
                q_b: gguf.read_tensor_f32(&format!("{p}.attn.query.bias"))?,
                k_w: LinearWeight::load(gguf, &format!("{p}.attn.key.weight"), d_enc, d_enc)?,
                v_w: LinearWeight::load(gguf, &format!("{p}.attn.value.weight"), d_enc, d_enc)?,
                v_b: gguf.read_tensor_f32(&format!("{p}.attn.value.bias"))?,
                out_w: LinearWeight::load(gguf, &format!("{p}.attn.out.weight"), d_enc, d_enc)?,
                out_b: gguf.read_tensor_f32(&format!("{p}.attn.out.bias"))?,
                mlp_ln_w: gguf.read_tensor_f32(&format!("{p}.mlp_ln.weight"))?,
                mlp_ln_b: gguf.read_tensor_f32(&format!("{p}.mlp_ln.bias"))?,
                fc1_w: LinearWeight::load(gguf, &format!("{p}.mlp.0.weight"), d_enc * 4, d_enc)?,
                fc1_b: gguf.read_tensor_f32(&format!("{p}.mlp.0.bias"))?,
                fc2_w: LinearWeight::load(gguf, &format!("{p}.mlp.2.weight"), d_enc, d_enc * 4)?,
                fc2_b: gguf.read_tensor_f32(&format!("{p}.mlp.2.bias"))?,
            });
        }

        let dec_tok_emb = gguf.read_tensor_f32("decoder.token_embedding.weight")?;
        check_len(
            "decoder.token_embedding.weight",
            &dec_tok_emb,
            cfg.n_vocab * d_dec,
        )?;
        let dec_pos_emb = gguf.read_tensor_f32("decoder.positional_embedding")?;
        check_len(
            "decoder.positional_embedding",
            &dec_pos_emb,
            cfg.n_text_ctx * d_dec,
        )?;
        let dec_ln_w = gguf.read_tensor_f32("decoder.ln.weight")?;
        check_len("decoder.ln.weight", &dec_ln_w, d_dec)?;
        let dec_ln_b = gguf.read_tensor_f32("decoder.ln.bias")?;
        check_len("decoder.ln.bias", &dec_ln_b, d_dec)?;
        let lm_head =
            LinearWeight::load(gguf, "decoder.token_embedding.weight", cfg.n_vocab, d_dec)?;

        let mut dec_blocks = Vec::with_capacity(cfg.n_text_layer);
        for l in 0..cfg.n_text_layer {
            let p = format!("decoder.blocks.{l}");
            dec_blocks.push(DecoderBlock {
                attn_ln_w: gguf.read_tensor_f32(&format!("{p}.attn_ln.weight"))?,
                attn_ln_b: gguf.read_tensor_f32(&format!("{p}.attn_ln.bias"))?,
                q_w: LinearWeight::load(gguf, &format!("{p}.attn.query.weight"), d_dec, d_dec)?,
                q_b: gguf.read_tensor_f32(&format!("{p}.attn.query.bias"))?,
                k_w: LinearWeight::load(gguf, &format!("{p}.attn.key.weight"), d_dec, d_dec)?,
                v_w: LinearWeight::load(gguf, &format!("{p}.attn.value.weight"), d_dec, d_dec)?,
                v_b: gguf.read_tensor_f32(&format!("{p}.attn.value.bias"))?,
                out_w: LinearWeight::load(gguf, &format!("{p}.attn.out.weight"), d_dec, d_dec)?,
                out_b: gguf.read_tensor_f32(&format!("{p}.attn.out.bias"))?,
                cross_ln_w: gguf.read_tensor_f32(&format!("{p}.cross_attn_ln.weight"))?,
                cross_ln_b: gguf.read_tensor_f32(&format!("{p}.cross_attn_ln.bias"))?,
                cross_q_w: LinearWeight::load(
                    gguf,
                    &format!("{p}.cross_attn.query.weight"),
                    d_dec,
                    d_dec,
                )?,
                cross_q_b: gguf.read_tensor_f32(&format!("{p}.cross_attn.query.bias"))?,
                cross_k_w: LinearWeight::load(
                    gguf,
                    &format!("{p}.cross_attn.key.weight"),
                    d_dec,
                    d_dec,
                )?,
                cross_v_w: LinearWeight::load(
                    gguf,
                    &format!("{p}.cross_attn.value.weight"),
                    d_dec,
                    d_dec,
                )?,
                cross_v_b: gguf.read_tensor_f32(&format!("{p}.cross_attn.value.bias"))?,
                cross_out_w: LinearWeight::load(
                    gguf,
                    &format!("{p}.cross_attn.out.weight"),
                    d_dec,
                    d_dec,
                )?,
                cross_out_b: gguf.read_tensor_f32(&format!("{p}.cross_attn.out.bias"))?,
                mlp_ln_w: gguf.read_tensor_f32(&format!("{p}.mlp_ln.weight"))?,
                mlp_ln_b: gguf.read_tensor_f32(&format!("{p}.mlp_ln.bias"))?,
                fc1_w: LinearWeight::load(gguf, &format!("{p}.mlp.0.weight"), d_dec * 4, d_dec)?,
                fc1_b: gguf.read_tensor_f32(&format!("{p}.mlp.0.bias"))?,
                fc2_w: LinearWeight::load(gguf, &format!("{p}.mlp.2.weight"), d_dec, d_dec * 4)?,
                fc2_b: gguf.read_tensor_f32(&format!("{p}.mlp.2.bias"))?,
            });
        }

        let mel_extractor = WhisperMelExtractor::new(cfg.n_mels);
        Ok(Self {
            config: cfg,
            tokenizer,
            mel_extractor,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            enc_pos_emb,
            enc_blocks,
            enc_ln_w,
            enc_ln_b,
            dec_tok_emb,
            dec_pos_emb,
            dec_blocks,
            dec_ln_w,
            dec_ln_b,
            lm_head,
        })
    }

    /// Encodes `[n_mels, 3000]` Mel features into `[n_audio_ctx, d_model]` encoder states.
    pub fn encode(&self, mel: &[f32]) -> Vec<f32> {
        let d = self.config.n_audio_state;
        let t1 = WHISPER_N_FRAMES;
        let t2 = self.config.n_audio_ctx;

        // Conv1: [n_mels, 3000] -> [d, 3000], kernel 3, stride 1, pad 1
        let mut x1 = conv1d_k3(
            mel,
            self.config.n_mels,
            t1,
            d,
            1,
            &self.conv1_w,
            &self.conv1_b,
        );
        gelu_f32(&mut x1);

        // Conv2: [d, 3000] -> [d, 1500], kernel 3, stride 2, pad 1
        let mut x2 = conv1d_k3(&x1, d, t1, d, 2, &self.conv2_w, &self.conv2_b);
        gelu_f32(&mut x2);

        // Transpose [d, t2] -> [t2, d] + positional embedding
        let mut h = vec![0.0f32; t2 * d];
        for t in 0..t2 {
            for c in 0..d {
                h[t * d + c] = x2[c * t2 + t] + self.enc_pos_emb[t * d + c];
            }
        }

        for blk in &self.enc_blocks {
            let mut norm = h.clone();
            for t in 0..t2 {
                layernorm_f32(
                    &mut norm[t * d..(t + 1) * d],
                    &blk.attn_ln_w,
                    &blk.attn_ln_b,
                    1e-5,
                );
            }
            let q = blk.q_w.matmul(&norm, t2, Some(&blk.q_b));
            let k = blk.k_w.matmul(&norm, t2, None);
            let v = blk.v_w.matmul(&norm, t2, Some(&blk.v_b));
            let attn =
                multi_head_attention(&q, &k, &v, t2, t2, self.config.n_audio_head, d, false, None);
            let proj = blk.out_w.matmul(&attn, t2, Some(&blk.out_b));
            for i in 0..h.len() {
                h[i] += proj[i];
            }

            let mut mlp_in = h.clone();
            for t in 0..t2 {
                layernorm_f32(
                    &mut mlp_in[t * d..(t + 1) * d],
                    &blk.mlp_ln_w,
                    &blk.mlp_ln_b,
                    1e-5,
                );
            }
            let mut fc1 = blk.fc1_w.matmul(&mlp_in, t2, Some(&blk.fc1_b));
            gelu_f32(&mut fc1);
            let fc2 = blk.fc2_w.matmul(&fc1, t2, Some(&blk.fc2_b));
            for i in 0..h.len() {
                h[i] += fc2[i];
            }
        }

        for t in 0..t2 {
            layernorm_f32(
                &mut h[t * d..(t + 1) * d],
                &self.enc_ln_w,
                &self.enc_ln_b,
                1e-5,
            );
        }
        h
    }

    /// Transcribes a single `<= 30s` `16 kHz` Mono `f32` speech chunk with DTW word alignment
    /// and mandatory anti-hallucination + temperature fallback guards.
    pub fn transcribe_chunk(
        &self,
        pcm_16k: &[f32],
        segment_start_ms: u64,
        chunk_duration_ms: u64,
        force_lang: Option<Iso639_1>,
    ) -> Result<ChunkDecodeOutput> {
        let mel = self.mel_extractor.extract(pcm_16k);
        let enc_out = self.encode(&mel);

        // Precompute cross-attention K and V once for all decoder layers.
        let t_enc = self.config.n_audio_ctx;
        let cross_kv: Vec<(Vec<f32>, Vec<f32>)> = self
            .dec_blocks
            .iter()
            .map(|b| {
                let k = b.cross_k_w.matmul(&enc_out, t_enc, None);
                let v = b.cross_v_w.matmul(&enc_out, t_enc, Some(&b.cross_v_b));
                (k, v)
            })
            .collect();

        // Determine spoken language (3s/first-step LID or forced).
        let (detected_lang, lang_prob) = match force_lang {
            Some(lang) => (lang, 1.0),
            None => self.detect_language(&cross_kv)?,
        };
        let lang_tok = self
            .tokenizer
            .language_token_id(detected_lang)
            .ok_or_else(|| {
                AsrError::Tokenizer(format!(
                    "language `{}` missing in model",
                    detected_lang.as_str()
                ))
            })?;

        let prompt = [
            self.tokenizer.sot,
            lang_tok,
            self.tokenizer.transcribe,
            self.tokenizer.no_timestamps,
        ];

        for &temp in &TEMPERATURE_LADDER {
            let attempt = self.decode_with_temperature(
                &prompt,
                &cross_kv,
                segment_start_ms,
                chunk_duration_ms,
                detected_lang,
                lang_prob,
                temp,
            )?;
            match evaluate_guards(&attempt.text, attempt.no_speech_prob, attempt.avg_logprob) {
                GuardVerdict::Accept => return Ok(attempt),
                GuardVerdict::SuppressSilence => {
                    return Ok(ChunkDecodeOutput {
                        text: String::new(),
                        words: Vec::new(),
                        suppressed: true,
                        ..attempt
                    });
                }
                GuardVerdict::RetryHigherTemperature => continue,
            }
        }

        // If all temperatures tripped loop guards, suppress safely rather than emitting garbage.
        Ok(ChunkDecodeOutput {
            detected_lang,
            lang_prob,
            text: String::new(),
            words: Vec::new(),
            no_speech_prob: 1.0,
            avg_logprob: -5.0,
            suppressed: true,
        })
    }

    fn detect_language(&self, cross_kv: &[(Vec<f32>, Vec<f32>)]) -> Result<(Iso639_1, f32)> {
        let mut self_k = vec![Vec::new(); self.dec_blocks.len()];
        let mut self_v = vec![Vec::new(); self.dec_blocks.len()];
        let (logits, _) = self.decoder_step(
            self.tokenizer.sot,
            0,
            &mut self_k,
            &mut self_v,
            cross_kv,
            false,
        );
        let langs = self.tokenizer.language_tokens();
        if langs.is_empty() {
            return Err(AsrError::Tokenizer(
                "no language tokens in model".to_owned(),
            ));
        }
        let mut lang_logits: Vec<f32> = langs.iter().map(|&(_, id)| logits[id as usize]).collect();
        softmax_inplace(&mut lang_logits);
        let mut best_idx = 0usize;
        let mut best_p = -1.0f32;
        for (i, &p) in lang_logits.iter().enumerate() {
            if p > best_p {
                best_p = p;
                best_idx = i;
            }
        }
        Ok((langs[best_idx].0, best_p))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_with_temperature(
        &self,
        prompt: &[u32],
        cross_kv: &[(Vec<f32>, Vec<f32>)],
        segment_start_ms: u64,
        chunk_duration_ms: u64,
        detected_lang: Iso639_1,
        lang_prob: f32,
        temperature: f32,
    ) -> Result<ChunkDecodeOutput> {
        let mut self_k = vec![Vec::new(); self.dec_blocks.len()];
        let mut self_v = vec![Vec::new(); self.dec_blocks.len()];

        let mut last_logits = Vec::new();
        let mut no_speech_prob = 0.0f32;
        for (pos, &tok) in prompt.iter().enumerate() {
            let (logits, _) =
                self.decoder_step(tok, pos, &mut self_k, &mut self_v, cross_kv, false);
            if pos == 0 {
                let mut probs = logits.clone();
                softmax_inplace(&mut probs);
                no_speech_prob = probs[self.tokenizer.no_speech as usize];
            }
            last_logits = logits;
        }

        let max_gen = self.config.n_text_ctx.saturating_sub(prompt.len()).min(224);
        let mut gen_ids = Vec::new();
        let mut tok_attns = Vec::new();
        let mut logprob_sum = 0.0f32;
        let active_enc_frames = ((chunk_duration_ms.div_ceil(ENCODER_FRAME_MS)) as usize)
            .clamp(1, MAX_ENCODER_FRAMES)
            .min(self.config.n_audio_ctx);

        for step in 0..max_gen {
            let mut scaled = last_logits.clone();
            if temperature > 0.0 {
                let inv_t = 1.0 / temperature;
                for v in &mut scaled {
                    *v *= inv_t;
                }
            }
            softmax_inplace(&mut scaled);
            let (next_id, prob) = if temperature > 0.0 {
                let seed = segment_start_ms
                    ^ ((step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ (u64::from(temperature.to_bits()).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                sample_prob(&scaled, seed)
            } else {
                argmax_prob(&scaled)
            };
            if next_id == self.tokenizer.eot {
                break;
            }
            logprob_sum += prob.max(1e-9).ln();
            gen_ids.push(next_id);

            let pos = prompt.len() + step;
            let (logits, cross_attn_weights) =
                self.decoder_step(next_id, pos, &mut self_k, &mut self_v, cross_kv, true);
            last_logits = logits;

            if !self.tokenizer.is_special(next_id) {
                let mut mean_attn = vec![0.0f32; active_enc_frames];
                let mut count = 0usize;
                for &(layer_idx, head_idx) in &self.config.alignment_heads {
                    if let Some(layer_heads) = cross_attn_weights.get(layer_idx)
                        && let Some(head_vec) = layer_heads.get(head_idx)
                    {
                        for f in 0..active_enc_frames.min(head_vec.len()) {
                            mean_attn[f] += head_vec[f];
                        }
                        count += 1;
                    }
                }
                if count > 0 {
                    let inv = 1.0 / count as f32;
                    for v in &mut mean_attn {
                        *v *= inv;
                    }
                }
                tok_attns.push(TokenAttention {
                    piece: self.tokenizer.decode_piece(next_id),
                    prob,
                    attn: mean_attn,
                });
            }
        }

        let text = self.tokenizer.decode_tokens(&gen_ids);
        let words = align_words_dtw(&tok_attns, segment_start_ms, chunk_duration_ms);
        let avg_logprob = if gen_ids.is_empty() {
            -5.0
        } else {
            logprob_sum / gen_ids.len() as f32
        };

        Ok(ChunkDecodeOutput {
            detected_lang,
            lang_prob,
            text,
            words,
            no_speech_prob,
            avg_logprob,
            suppressed: false,
        })
    }

    fn decoder_step(
        &self,
        token: u32,
        pos: usize,
        self_k: &mut [Vec<f32>],
        self_v: &mut [Vec<f32>],
        cross_kv: &[(Vec<f32>, Vec<f32>)],
        capture_cross_attn: bool,
    ) -> (Vec<f32>, Vec<Vec<Vec<f32>>>) {
        let d = self.config.n_text_state;
        let t_enc = self.config.n_audio_ctx;
        let tok_off = token as usize * d;
        let pos_off = pos * d;
        let mut x = vec![0.0f32; d];
        for i in 0..d {
            x[i] = self.dec_tok_emb[tok_off + i] + self.dec_pos_emb[pos_off + i];
        }

        let mut all_cross_attn = Vec::new();
        for (l, blk) in self.dec_blocks.iter().enumerate() {
            let mut norm = x.clone();
            layernorm_f32(&mut norm, &blk.attn_ln_w, &blk.attn_ln_b, 1e-5);
            let q = blk.q_w.matmul(&norm, 1, Some(&blk.q_b));
            let k = blk.k_w.matmul(&norm, 1, None);
            let v = blk.v_w.matmul(&norm, 1, Some(&blk.v_b));
            self_k[l].extend_from_slice(&k);
            self_v[l].extend_from_slice(&v);
            let t_self = self_k[l].len() / d;
            let attn = multi_head_attention(
                &q,
                &self_k[l],
                &self_v[l],
                1,
                t_self,
                self.config.n_text_head,
                d,
                false,
                None,
            );
            let proj = blk.out_w.matmul(&attn, 1, Some(&blk.out_b));
            for i in 0..d {
                x[i] += proj[i];
            }

            let mut cnorm = x.clone();
            layernorm_f32(&mut cnorm, &blk.cross_ln_w, &blk.cross_ln_b, 1e-5);
            let cq = blk.cross_q_w.matmul(&cnorm, 1, Some(&blk.cross_q_b));
            let mut layer_attn = if capture_cross_attn {
                Some(vec![vec![0.0f32; t_enc]; self.config.n_text_head])
            } else {
                None
            };
            let cattn = multi_head_attention(
                &cq,
                &cross_kv[l].0,
                &cross_kv[l].1,
                1,
                t_enc,
                self.config.n_text_head,
                d,
                false,
                layer_attn.as_mut(),
            );
            if let Some(la) = layer_attn {
                all_cross_attn.push(la);
            }
            let cproj = blk.cross_out_w.matmul(&cattn, 1, Some(&blk.cross_out_b));
            for i in 0..d {
                x[i] += cproj[i];
            }

            let mut mnorm = x.clone();
            layernorm_f32(&mut mnorm, &blk.mlp_ln_w, &blk.mlp_ln_b, 1e-5);
            let mut fc1 = blk.fc1_w.matmul(&mnorm, 1, Some(&blk.fc1_b));
            gelu_f32(&mut fc1);
            let fc2 = blk.fc2_w.matmul(&fc1, 1, Some(&blk.fc2_b));
            for i in 0..d {
                x[i] += fc2[i];
            }
        }

        layernorm_f32(&mut x, &self.dec_ln_w, &self.dec_ln_b, 1e-5);
        let logits = self.lm_head.matmul(&x, 1, None);
        (logits, all_cross_attn)
    }
}

fn conv1d_k3(
    input: &[f32],
    in_c: usize,
    in_t: usize,
    out_c: usize,
    stride: usize,
    weight: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let out_t = in_t.div_ceil(stride);
    let mut out = vec![0.0f32; out_c * out_t];
    for oc in 0..out_c {
        let b = bias[oc];
        for ot in 0..out_t {
            let center = ot * stride;
            let mut acc = b;
            for ic in 0..in_c {
                let w_base = (oc * in_c + ic) * 3;
                for k in 0..3 {
                    let it = center as isize + k as isize - 1;
                    if it >= 0 && (it as usize) < in_t {
                        acc += input[ic * in_t + it as usize] * weight[w_base + k];
                    }
                }
            }
            out[oc * out_t + ot] = acc;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn multi_head_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tq: usize,
    tk: usize,
    n_heads: usize,
    d_model: usize,
    causal: bool,
    mut record_weights: Option<&mut Vec<Vec<f32>>>,
) -> Vec<f32> {
    let hd = d_model / n_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0f32; tq * d_model];
    let mut scores = vec![0.0f32; tk];

    for h in 0..n_heads {
        let h_off = h * hd;
        for i in 0..tq {
            let q_slice = &q[i * d_model + h_off..i * d_model + h_off + hd];
            for j in 0..tk {
                if causal && j > i {
                    scores[j] = f32::NEG_INFINITY;
                } else {
                    let k_slice = &k[j * d_model + h_off..j * d_model + h_off + hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q_slice[d] * k_slice[d];
                    }
                    scores[j] = dot * scale;
                }
            }
            softmax_inplace(&mut scores);
            if let Some(rec) = record_weights.as_deref_mut()
                && i == 0
                && let Some(dst) = rec.get_mut(h)
            {
                let n = dst.len().min(tk);
                dst[..n].copy_from_slice(&scores[..n]);
            }
            let out_slice = &mut out[i * d_model + h_off..i * d_model + h_off + hd];
            for j in 0..tk {
                let w = scores[j];
                let v_slice = &v[j * d_model + h_off..j * d_model + h_off + hd];
                for d in 0..hd {
                    out_slice[d] += w * v_slice[d];
                }
            }
        }
    }
    out
}

fn argmax_prob(probs: &[f32]) -> (u32, f32) {
    let mut best_id = 0usize;
    let mut best_p = -1.0f32;
    for (i, &p) in probs.iter().enumerate() {
        if p > best_p {
            best_p = p;
            best_id = i;
        }
    }
    (best_id as u32, best_p)
}

/// Deterministic categorical sampling over `probs` using SplitMix64 for temperature fallback.
fn sample_prob(probs: &[f32], seed: u64) -> (u32, f32) {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);

    let mut cdf = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p.max(0.0);
        if u < cdf {
            return (i as u32, p);
        }
    }
    argmax_prob(probs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_prob_is_deterministic_and_explores_beyond_argmax() {
        let probs = [0.55f32, 0.30, 0.15];
        assert_eq!(sample_prob(&probs, 42), sample_prob(&probs, 42));
        let mut seen = [false; 3];
        for seed in 0..32u64 {
            let (id, _) = sample_prob(&probs, seed);
            seen[id as usize] = true;
        }
        assert!(seen[0] && seen[1]);
    }
}
