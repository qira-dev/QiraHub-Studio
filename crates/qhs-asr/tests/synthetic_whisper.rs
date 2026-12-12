//! End-to-end synthetic GGUF v3 Whisper inference test (`qhs-asr` Phase 3).

use qhs_asr::{GgufFile, WhisperModel, transcribe_segments};
use qhs_core::{Iso639_1, contracts::SpeechSegment, threading::CorePool, wal::WalWriter};
use std::sync::Mutex;

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    push_str(buf, k);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_kv_str_array(buf: &mut Vec<u8>, k: &str, items: &[&str]) {
    push_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes()); // Array
    buf.extend_from_slice(&8u32.to_le_bytes()); // String
    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
    for s in items {
        push_str(buf, s);
    }
}

#[test]
fn loads_synthetic_gguf_whisper_and_runs_full_encoder_decoder_dtw_pipeline() {
    let n_mels = 80usize;
    let d = 32usize;
    let n_audio_ctx = 1500usize;
    let n_text_ctx = 16usize;
    let vocab = [
        "hello",
        "Ġworld",
        "<|endoftext|>",
        "<|startoftranscript|>",
        "<|en|>",
        "<|translate|>",
        "<|transcribe|>",
        "<|nospeech|>",
        "<|notimestamps|>",
        "<|0.00|>",
    ];
    let n_vocab = vocab.len();

    let mut tensors: Vec<(&str, Vec<u64>, Vec<f32>)> = Vec::new();
    let ones = |n: usize| vec![0.05f32; n];
    let zeros = |n: usize| vec![0.0f32; n];

    tensors.push((
        "encoder.conv1.weight",
        vec![d as u64, n_mels as u64, 3],
        ones(d * n_mels * 3),
    ));
    tensors.push(("encoder.conv1.bias", vec![d as u64], zeros(d)));
    tensors.push((
        "encoder.conv2.weight",
        vec![d as u64, d as u64, 3],
        ones(d * d * 3),
    ));
    tensors.push(("encoder.conv2.bias", vec![d as u64], zeros(d)));
    tensors.push((
        "encoder.positional_embedding",
        vec![n_audio_ctx as u64, d as u64],
        zeros(n_audio_ctx * d),
    ));
    tensors.push(("encoder.ln_post.weight", vec![d as u64], ones(d)));
    tensors.push(("encoder.ln_post.bias", vec![d as u64], zeros(d)));

    // 1 encoder block
    tensors.push(("encoder.blocks.0.attn_ln.weight", vec![d as u64], ones(d)));
    tensors.push(("encoder.blocks.0.attn_ln.bias", vec![d as u64], zeros(d)));
    tensors.push((
        "encoder.blocks.0.attn.query.weight",
        vec![d as u64, d as u64],
        ones(d * d),
    ));
    tensors.push(("encoder.blocks.0.attn.query.bias", vec![d as u64], zeros(d)));
    tensors.push((
        "encoder.blocks.0.attn.key.weight",
        vec![d as u64, d as u64],
        ones(d * d),
    ));
    tensors.push((
        "encoder.blocks.0.attn.value.weight",
        vec![d as u64, d as u64],
        ones(d * d),
    ));
    tensors.push(("encoder.blocks.0.attn.value.bias", vec![d as u64], zeros(d)));
    tensors.push((
        "encoder.blocks.0.attn.out.weight",
        vec![d as u64, d as u64],
        ones(d * d),
    ));
    tensors.push(("encoder.blocks.0.attn.out.bias", vec![d as u64], zeros(d)));
    tensors.push(("encoder.blocks.0.mlp_ln.weight", vec![d as u64], ones(d)));
    tensors.push(("encoder.blocks.0.mlp_ln.bias", vec![d as u64], zeros(d)));
    tensors.push((
        "encoder.blocks.0.mlp.0.weight",
        vec![(d * 4) as u64, d as u64],
        ones(d * 4 * d),
    ));
    tensors.push((
        "encoder.blocks.0.mlp.0.bias",
        vec![(d * 4) as u64],
        zeros(d * 4),
    ));
    tensors.push((
        "encoder.blocks.0.mlp.2.weight",
        vec![d as u64, (d * 4) as u64],
        ones(d * d * 4),
    ));
    tensors.push(("encoder.blocks.0.mlp.2.bias", vec![d as u64], zeros(d)));

    // Decoder embeddings: bias token 0 ("hello") slightly higher than token 2 (EOT)
    let mut tok_emb = vec![0.01f32; n_vocab * d];
    for c in 0..d {
        tok_emb[2 * d + c] = 0.02; // <|endoftext|> slightly positive so decode terminates cleanly
    }
    tensors.push((
        "decoder.token_embedding.weight",
        vec![n_vocab as u64, d as u64],
        tok_emb,
    ));
    tensors.push((
        "decoder.positional_embedding",
        vec![n_text_ctx as u64, d as u64],
        zeros(n_text_ctx * d),
    ));
    tensors.push(("decoder.ln.weight", vec![d as u64], ones(d)));
    tensors.push(("decoder.ln.bias", vec![d as u64], zeros(d)));

    // 1 decoder block
    tensors.push(("decoder.blocks.0.attn_ln.weight", vec![d as u64], ones(d)));
    tensors.push(("decoder.blocks.0.attn_ln.bias", vec![d as u64], zeros(d)));
    tensors.push((
        "decoder.blocks.0.attn.query.weight",
        vec![d as u64, d as u64],
        ones(d * d),
    ));
    tensors.push(("decoder.blocks.0.attn.query.bias", vec![d as u64], zeros(d)));
    tensors.push((
        "decoder.blocks.0.attn.key.weight",
        vec![d as u64, d as u64],
        ones(d * d),
    ));
    tensors.push((
        "decoder.blocks.0.attn.value.weight",
        vec![d as u64, d as u64],
        ones(d * d),
    ));
    tensors.push(("decoder.blocks.0.attn.value.bias", vec![d as u64], zeros(d)));
    tensors.push((
        "decoder.blocks.0.attn.out.weight",
        vec![d as u64, d as u64],
        ones(d * d),
    ));
    tensors.push(("decoder.blocks.0.attn.out.bias", vec![d as u64], zeros(d)));
    tensors.push((
        "decoder.blocks.0.cross_attn_ln.weight",
        vec![d as u64],
        ones(d),
    ));
    tensors.push((
        "decoder.blocks.0.cross_attn_ln.bias",
        vec![d as u64],
        zeros(d),
    ));
    tensors.push((
        "decoder.blocks.0.cross_attn.query.weight",
        vec![d as u64, d as u64],
        ones(d * d),
    ));
    tensors.push((
        "decoder.blocks.0.cross_attn.query.bias",
        vec![d as u64],
        zeros(d),
    ));
    tensors.push((
        "decoder.blocks.0.cross_attn.key.weight",
        vec![d as u64, d as u64],
        ones(d * d),
    ));
    tensors.push((
        "decoder.blocks.0.cross_attn.value.weight",
        vec![d as u64, d as u64],
        ones(d * d),
    ));
    tensors.push((
        "decoder.blocks.0.cross_attn.value.bias",
        vec![d as u64],
        zeros(d),
    ));
    tensors.push((
        "decoder.blocks.0.cross_attn.out.weight",
        vec![d as u64, d as u64],
        ones(d * d),
    ));
    tensors.push((
        "decoder.blocks.0.cross_attn.out.bias",
        vec![d as u64],
        zeros(d),
    ));
    tensors.push(("decoder.blocks.0.mlp_ln.weight", vec![d as u64], ones(d)));
    tensors.push(("decoder.blocks.0.mlp_ln.bias", vec![d as u64], zeros(d)));
    tensors.push((
        "decoder.blocks.0.mlp.0.weight",
        vec![(d * 4) as u64, d as u64],
        ones(d * 4 * d),
    ));
    tensors.push((
        "decoder.blocks.0.mlp.0.bias",
        vec![(d * 4) as u64],
        zeros(d * 4),
    ));
    tensors.push((
        "decoder.blocks.0.mlp.2.weight",
        vec![d as u64, (d * 4) as u64],
        ones(d * d * 4),
    ));
    tensors.push(("decoder.blocks.0.mlp.2.bias", vec![d as u64], zeros(d)));

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&11u64.to_le_bytes()); // 11 kv entries

    push_kv_u32(&mut buf, "whisper.mel_bins", n_mels as u32);
    push_kv_u32(&mut buf, "whisper.audio_ctx", n_audio_ctx as u32);
    push_kv_u32(&mut buf, "whisper.audio_state", d as u32);
    push_kv_u32(&mut buf, "whisper.audio_head", 2);
    push_kv_u32(&mut buf, "whisper.audio_layer", 1);
    push_kv_u32(&mut buf, "whisper.text_ctx", n_text_ctx as u32);
    push_kv_u32(&mut buf, "whisper.text_state", d as u32);
    push_kv_u32(&mut buf, "whisper.text_head", 2);
    push_kv_u32(&mut buf, "whisper.text_layer", 1);
    push_kv_u32(&mut buf, "whisper.vocab_size", n_vocab as u32);
    push_kv_str_array(&mut buf, "tokenizer.ggml.tokens", &vocab);

    let mut offset = 0u64;
    for (name, dims, data) in &tensors {
        push_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &dim in dims {
            buf.extend_from_slice(&dim.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&offset.to_le_bytes());
        offset += (data.len() * 4) as u64;
    }
    while !buf.len().is_multiple_of(32) {
        buf.push(0);
    }
    for (_, _, data) in &tensors {
        for &v in data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    let gguf = GgufFile::from_bytes(buf).unwrap();
    let model = WhisperModel::from_gguf(&gguf).unwrap();

    let pcm = vec![0.02f32; 16_000];
    let segs = vec![SpeechSegment {
        id: 0,
        start_ms: 0,
        end_ms: 1_000,
        pcm_range: (0, 16_000),
    }];
    let tmp = std::env::temp_dir().join(format!("qhs-synth-whisper-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let wal_path = tmp.join("wal.jsonl");
    let wal = Mutex::new(WalWriter::restart(&wal_path).unwrap());
    let pool = CorePool::with_workers(1).unwrap();
    let force: Iso639_1 = "en".parse().unwrap();

    let transcript =
        transcribe_segments(&model, &pcm, &segs, Some(force), None, Some(&wal), &pool).unwrap();
    assert!(transcript.segments.len() <= 1);
    let _ = std::fs::remove_dir_all(&tmp);
}
