//! End-to-end synthetic GGUF v3 NLLB-200 (M2M100) translation test (`qhs-translate` Phase 4).

use qhs_asr::gguf::GgufFile;
use qhs_core::{
    Iso639_1, NllbLangCode,
    contracts::{MasterSegment, MasterTranscript},
    wal::{WalState, WalWriter},
};
use qhs_translate::{NllbModel, translate_transcript};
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

fn push_kv_f32_array(buf: &mut Vec<u8>, k: &str, items: &[f32]) {
    push_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes()); // Array
    buf.extend_from_slice(&6u32.to_le_bytes()); // Float32
    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
    for &v in items {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

#[test]
fn loads_synthetic_gguf_nllb_and_translates_transcript_with_wal_resume() {
    let d = 8usize;
    let ff = 16usize;
    let max_pos = 32usize;
    let vocab = [
        "<s>",
        "<pad>",
        "</s>",
        "<unk>",
        "▁hello",
        "▁world",
        "▁হ্যালো",
        "eng_Latn",
        "ben_Beng",
    ];
    let scores = [0.0f32, 0.0, 0.0, -10.0, -1.0, -1.5, -1.0, -2.0, -2.0];
    let n_vocab = vocab.len();

    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let ones = |n: usize| vec![0.05f32; n];
    let zeros = |n: usize| vec![0.0f32; n];

    let mut shared_emb = vec![0.01f32; n_vocab * d];
    for c in 0..d {
        // Bias EOS token (index 2 = "</s>") slightly higher so autoregressive decoding halts cleanly
        shared_emb[2 * d + c] = 0.04;
        // Bias Bengali greeting token (index 6) slightly positive too
        shared_emb[6 * d + c] = 0.02;
    }
    tensors.push((
        "model.shared.weight".into(),
        vec![n_vocab as u64, d as u64],
        shared_emb,
    ));
    tensors.push(("encoder.layer_norm.weight".into(), vec![d as u64], ones(d)));
    tensors.push(("encoder.layer_norm.bias".into(), vec![d as u64], zeros(d)));
    tensors.push(("decoder.layer_norm.weight".into(), vec![d as u64], ones(d)));
    tensors.push(("decoder.layer_norm.bias".into(), vec![d as u64], zeros(d)));

    // 1 encoder layer
    let ep = "encoder.layers.0";
    tensors.push((
        format!("{ep}.self_attn_layer_norm.weight"),
        vec![d as u64],
        ones(d),
    ));
    tensors.push((
        format!("{ep}.self_attn_layer_norm.bias"),
        vec![d as u64],
        zeros(d),
    ));
    for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
        tensors.push((
            format!("{ep}.self_attn.{proj}.weight"),
            vec![d as u64, d as u64],
            ones(d * d),
        ));
        tensors.push((
            format!("{ep}.self_attn.{proj}.bias"),
            vec![d as u64],
            zeros(d),
        ));
    }
    tensors.push((
        format!("{ep}.final_layer_norm.weight"),
        vec![d as u64],
        ones(d),
    ));
    tensors.push((
        format!("{ep}.final_layer_norm.bias"),
        vec![d as u64],
        zeros(d),
    ));
    tensors.push((
        format!("{ep}.fc1.weight"),
        vec![ff as u64, d as u64],
        ones(ff * d),
    ));
    tensors.push((format!("{ep}.fc1.bias"), vec![ff as u64], zeros(ff)));
    tensors.push((
        format!("{ep}.fc2.weight"),
        vec![d as u64, ff as u64],
        ones(d * ff),
    ));
    tensors.push((format!("{ep}.fc2.bias"), vec![d as u64], zeros(d)));

    // 1 decoder layer
    let dp = "decoder.layers.0";
    tensors.push((
        format!("{dp}.self_attn_layer_norm.weight"),
        vec![d as u64],
        ones(d),
    ));
    tensors.push((
        format!("{dp}.self_attn_layer_norm.bias"),
        vec![d as u64],
        zeros(d),
    ));
    for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
        tensors.push((
            format!("{dp}.self_attn.{proj}.weight"),
            vec![d as u64, d as u64],
            ones(d * d),
        ));
        tensors.push((
            format!("{dp}.self_attn.{proj}.bias"),
            vec![d as u64],
            zeros(d),
        ));
    }
    tensors.push((
        format!("{dp}.encoder_attn_layer_norm.weight"),
        vec![d as u64],
        ones(d),
    ));
    tensors.push((
        format!("{dp}.encoder_attn_layer_norm.bias"),
        vec![d as u64],
        zeros(d),
    ));
    for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
        tensors.push((
            format!("{dp}.encoder_attn.{proj}.weight"),
            vec![d as u64, d as u64],
            ones(d * d),
        ));
        tensors.push((
            format!("{dp}.encoder_attn.{proj}.bias"),
            vec![d as u64],
            zeros(d),
        ));
    }
    tensors.push((
        format!("{dp}.final_layer_norm.weight"),
        vec![d as u64],
        ones(d),
    ));
    tensors.push((
        format!("{dp}.final_layer_norm.bias"),
        vec![d as u64],
        zeros(d),
    ));
    tensors.push((
        format!("{dp}.fc1.weight"),
        vec![ff as u64, d as u64],
        ones(ff * d),
    ));
    tensors.push((format!("{dp}.fc1.bias"), vec![ff as u64], zeros(ff)));
    tensors.push((
        format!("{dp}.fc2.weight"),
        vec![d as u64, ff as u64],
        ones(d * ff),
    ));
    tensors.push((format!("{dp}.fc2.bias"), vec![d as u64], zeros(d)));

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&9u64.to_le_bytes()); // 9 kv entries

    push_kv_u32(&mut buf, "nllb.d_model", d as u32);
    push_kv_u32(&mut buf, "nllb.d_ff", ff as u32);
    push_kv_u32(&mut buf, "nllb.n_heads", 2);
    push_kv_u32(&mut buf, "nllb.enc_layers", 1);
    push_kv_u32(&mut buf, "nllb.dec_layers", 1);
    push_kv_u32(&mut buf, "nllb.vocab_size", n_vocab as u32);
    push_kv_u32(&mut buf, "nllb.max_pos", max_pos as u32);
    push_kv_str_array(&mut buf, "tokenizer.ggml.tokens", &vocab);
    push_kv_f32_array(&mut buf, "tokenizer.ggml.scores", &scores);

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
    let model = NllbModel::from_gguf(&gguf).unwrap();
    let eng = NllbLangCode::from_tag("eng_Latn").unwrap();
    let ben = NllbLangCode::from_tag("ben_Beng").unwrap();

    // Direct translation runs end-to-end without error
    let _single = model.translate("hello world", eng, ben).unwrap();

    // Full transcript + WAL write & resume
    let en_iso: Iso639_1 = "en".parse().unwrap();
    let bn_iso: Iso639_1 = "bn".parse().unwrap();
    let master = MasterTranscript {
        segments: vec![
            MasterSegment {
                id: 0,
                start_ms: 100,
                end_ms: 900,
                detected_lang: en_iso,
                lang_prob: 0.99,
                text: "hello world".into(),
                words: vec![],
            },
            MasterSegment {
                id: 1,
                start_ms: 1000,
                end_ms: 1900,
                detected_lang: bn_iso,
                lang_prob: 0.99,
                text: "হ্যালো".into(),
                words: vec![],
            },
        ],
    };

    let tmp = std::env::temp_dir().join(format!("qhs-synth-nllb-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let wal_path = tmp.join("wal.jsonl");

    {
        let wal = Mutex::new(WalWriter::restart(&wal_path).unwrap());
        let tracks = translate_transcript(&model, &master, &[ben], None, Some(&wal)).unwrap();
        assert_eq!(tracks.len(), 1);
        let tr = &tracks[0];
        assert_eq!(tr.segments.len(), 2);
        assert_eq!(tr.segments[0].start_ms, 100);
        assert_eq!(tr.segments[0].end_ms, 900);
        assert_eq!(tr.segments[1].translated_text, "হ্যালো"); // same-language passthrough
    }

    // Resume from WAL: seg 0 & seg 1 already persisted
    let state = WalState::load(&wal_path).unwrap();
    assert!(state.is_translated(ben, 0));
    let wal = Mutex::new(WalWriter::resume(&wal_path).unwrap());
    let tracks_resumed =
        translate_transcript(&model, &master, &[ben], Some(&state), Some(&wal)).unwrap();
    assert_eq!(tracks_resumed[0].segments.len(), 2);
    assert_eq!(tracks_resumed[0].segments[1].translated_text, "হ্যালো");

    let _ = std::fs::remove_dir_all(&tmp);
}
