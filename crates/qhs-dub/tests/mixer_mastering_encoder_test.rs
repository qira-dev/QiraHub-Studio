use std::{f32::consts::PI, sync::Arc};

use qhs_dsp_vad::DUB_SAMPLE_RATE;
use qhs_dub::{
    AAC_FRAME_SAMPLES, AudioQualityProfile, EBU_TARGET_LUFS, EBU_TOLERANCE_LU, MIX_CHUNK_FRAMES,
    MixDialogueEvent, MixerConfig, OPUS_CODEC_DELAY_NS, OPUS_FRAME_SAMPLES, OPUS_PRE_SKIP,
    OPUS_SEEK_PRE_ROLL_NS, SharedStems, StreamingStudioMixer, TRUE_PEAK_CEILING_DBTP,
    build_aac_lc_audio_specific_config, build_esds_payload, build_opus_head, build_opus_tags,
    encode_aac_lc_stereo, encode_opus_stereo_vbr, master_ebu_r128_stereo,
    measure_integrated_lufs_stereo, write_ogg_opus_sidecar,
};
use symphonia::core::{
    codecs::{
        audio::{AudioCodecParameters, AudioDecoderOptions, well_known},
        registry::CodecRegistry,
    },
    formats::{FormatOptions, TrackType, probe::Hint},
    io::MediaSourceStream,
    meta::MetadataOptions,
    packet::Packet,
    units::{Duration as SymDuration, Timestamp},
};

fn sine_stereo(frames: usize, freq_hz: f32, amp: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let s = amp * (2.0 * PI * freq_hz * (i as f32 / DUB_SAMPLE_RATE as f32)).sin();
        out.push(s);
        out.push(s * 0.95);
    }
    out
}

fn rms_range(stereo: &[f32], start_frame: usize, end_frame: usize) -> f32 {
    let mut sum = 0.0f64;
    let count = (end_frame - start_frame) * 2;
    for &s in &stereo[start_frame * 2..end_frame * 2] {
        sum += f64::from(s) * f64::from(s);
    }
    (sum / count.max(1) as f64).sqrt() as f32
}

#[test]
fn streaming_mixer_sidechain_breath_guard_interlude_and_nan_guard() {
    // 6 seconds @ 48 kHz:
    // - 0.0..1.0s: active dubbed dialogue -> Music ducked (~ -15 dB)
    // - 1.0..4.0s: 3.0s musical interlude -> Music returns to 0 dB (> 2.0s threshold)
    // - 4.0..5.0s: raw breath-only noise (triggers_sidechain = false) -> Music NOT ducked
    // - Inject NaN/Inf in music stem -> zero-muted without poisoning mix bus
    let total_frames = 6 * DUB_SAMPLE_RATE as usize;
    let mut music = sine_stereo(total_frames, 220.0, 0.25);
    music[48_000 * 2] = f32::NAN;
    music[48_000 * 2 + 1] = f32::INFINITY;
    let sfx = sine_stereo(total_frames, 800.0, 0.05);

    let stems = Arc::new(SharedStems::from_vecs(music, sfx));
    // Verify Arc stems can be shared across 50 tracks with zero duplication.
    let shared_refs: Vec<Arc<SharedStems>> = (0..50).map(|_| Arc::clone(&stems)).collect();
    assert_eq!(Arc::strong_count(&stems), 51);
    drop(shared_refs);

    let events = vec![
        MixDialogueEvent {
            start_frame: 0,
            pcm_stereo_48k: sine_stereo(DUB_SAMPLE_RATE as usize, 440.0, 0.20),
            triggers_sidechain: true,
            is_overlap: false,
            rt60_seconds: 0.4,
        },
        MixDialogueEvent {
            start_frame: 4 * DUB_SAMPLE_RATE as usize,
            pcm_stereo_48k: sine_stereo(DUB_SAMPLE_RATE as usize, 300.0, 0.005),
            triggers_sidechain: false, // Raw breath noise: MUST NOT duck music!
            is_overlap: false,
            rt60_seconds: 0.0,
        },
    ];

    let mut mixer = StreamingStudioMixer::new(stems, &events, total_frames, MixerConfig::default());
    let first_chunk = mixer.next_chunk().expect("first 1s chunk");
    assert_eq!(first_chunk.len(), MIX_CHUNK_FRAMES * 2);

    let mut rest = Vec::new();
    while let Some(chunk) = mixer.next_chunk() {
        rest.extend_from_slice(&chunk);
    }
    let mut full = first_chunk;
    full.extend_from_slice(&rest);
    assert_eq!(full.len(), total_frames * 2);
    assert!(
        full.iter().all(|v| v.is_finite()),
        "mix bus must contain 0 NaN/Inf"
    );

    // In 3.0..4.0s (interlude) and 4.0..5.0s (breath-only), music is at 0 dB (~0.175 RMS).
    let rms_interlude = rms_range(&full, 3 * 48_000 + 24_000, 4 * 48_000);
    let rms_breath = rms_range(&full, 4 * 48_000 + 24_000, 5 * 48_000);
    assert!(
        (rms_interlude - rms_breath).abs() < 0.02,
        "breath-only event must NOT duck music (interlude={rms_interlude}, breath={rms_breath})"
    );
    assert!(
        rms_interlude > 0.14,
        "music should return to 0 dB during >2s interlude"
    );
}

#[test]
fn ebu_r128_mastering_hits_minus_16_lufs_and_strict_minus_1_dbtp() {
    // Test 1: Quiet signal (-28 LUFS) boosted to -16 ± 1.0 LUFS.
    let mut quiet = sine_stereo(DUB_SAMPLE_RATE as usize * 2, 1_000.0, 0.06);
    let initial_lufs = measure_integrated_lufs_stereo(&quiet);
    assert!(initial_lufs < -20.0);

    let report_q = master_ebu_r128_stereo(&mut quiet, DUB_SAMPLE_RATE);
    assert!(
        (report_q.output_lufs - EBU_TARGET_LUFS).abs() <= EBU_TOLERANCE_LU,
        "expected -16 ± 1 LUFS, got {}",
        report_q.output_lufs
    );
    assert!(
        report_q.true_peak_dbtp <= TRUE_PEAK_CEILING_DBTP,
        "true peak {} exceeded -1.0 dBTP",
        report_q.true_peak_dbtp
    );
    assert_eq!(report_q.peaks_above_ceiling, 0);

    // Test 2: Hot signal with inter-sample overshoot peaks -> strictly limited <= -1.0 dBTP.
    let mut hot = sine_stereo(DUB_SAMPLE_RATE as usize * 2, 6_000.0, 1.35);
    let report_h = master_ebu_r128_stereo(&mut hot, DUB_SAMPLE_RATE);
    assert!(
        report_h.true_peak_dbtp <= TRUE_PEAK_CEILING_DBTP,
        "hot true peak {} exceeded -1.0 dBTP",
        report_h.true_peak_dbtp
    );
    assert_eq!(report_h.peaks_above_ceiling, 0);
}

#[test]
fn opus_and_aac_encoders_and_containers_decode_cleanly_in_symphonia() {
    assert_eq!(OPUS_PRE_SKIP, 312);
    assert_eq!(OPUS_CODEC_DELAY_NS, 6_500_000);
    assert_eq!(OPUS_SEEK_PRE_ROLL_NS, 80_000_000);

    let head = build_opus_head(2, OPUS_PRE_SKIP, DUB_SAMPLE_RATE);
    assert_eq!(&head[0..8], b"OpusHead");
    assert_eq!(head[9], 2);
    assert_eq!(u16::from_le_bytes([head[10], head[11]]), 312);

    let tags = build_opus_tags("QiraHub-Studio", &[("LANGUAGE", "bn")]);
    assert_eq!(&tags[0..8], b"OpusTags");

    // 0.5 seconds + 100 samples (to test EOS DiscardPadding).
    let frames = (DUB_SAMPLE_RATE as usize / 2) + 100;
    let pcm = sine_stereo(frames, 440.0, 0.25);

    let opus_std = encode_opus_stereo_vbr(&pcm, AudioQualityProfile::Standard).expect("opus std");
    let opus_studio =
        encode_opus_stereo_vbr(&pcm, AudioQualityProfile::Studio).expect("opus studio");
    assert_eq!(opus_std.len(), frames.div_ceil(OPUS_FRAME_SAMPLES));
    assert!(opus_std.last().unwrap().discard_padding_ns > 0);
    assert!(opus_studio[0].data.len() >= opus_std[0].data.len());

    // Write Ogg Opus sidecar and decode it end-to-end with Symphonia + symphonia-opus!
    let tmp_dir = std::env::temp_dir().join("qhs_phase10_enc_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let ogg_path = tmp_dir.join("sample.bn.opus");
    write_ogg_opus_sidecar(&ogg_path, &opus_std, "bn", "Bengali (AI Dub)")
        .expect("write ogg opus sidecar");

    let file = std::fs::File::open(&ogg_path).expect("open sidecar");
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    hint.with_extension("opus");
    let mut codecs = CodecRegistry::new();
    symphonia::default::register_enabled_codecs(&mut codecs);
    codecs.register_audio_decoder::<symphonia_opus::OpusDecoder>();
    let mut reader = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .expect("probe ogg opus");
    let track = reader.default_track(TrackType::Audio).expect("opus track");
    let audio_params = track
        .codec_params
        .as_ref()
        .expect("codec params")
        .audio()
        .expect("audio codec params");
    let mut decoder = codecs
        .make_audio_decoder(audio_params, &AudioDecoderOptions::default())
        .expect("make opus decoder");
    let mut decoded_packets = 0usize;
    while let Ok(Some(pkt)) = reader.next_packet() {
        let _audio = decoder.decode(&pkt).expect("symphonia-opus decode packet");
        decoded_packets += 1;
    }
    assert_eq!(decoded_packets, opus_std.len());

    // Verify AAC-LC AudioSpecificConfig, esds, and Symphonia AAC decoder!
    let asc = build_aac_lc_audio_specific_config(DUB_SAMPLE_RATE, 2);
    assert_eq!(asc, [0x11, 0x90]);
    let esds = build_esds_payload(&asc, 128_000, 96_000);
    assert!(esds.len() > 20);

    let aac_frames = encode_aac_lc_stereo(&pcm, AudioQualityProfile::Standard).expect("aac std");
    assert_eq!(aac_frames.len(), frames.div_ceil(AAC_FRAME_SAMPLES));

    let mut aac_params = AudioCodecParameters::new();
    aac_params
        .for_codec(well_known::CODEC_ID_AAC)
        .with_sample_rate(DUB_SAMPLE_RATE)
        .with_extra_data(asc.to_vec().into_boxed_slice());
    let mut aac_dec = codecs
        .make_audio_decoder(&aac_params, &AudioDecoderOptions::default())
        .expect("make aac decoder");
    let mut aac_sum_sq = 0.0f64;
    let mut aac_samples = 0usize;
    let mut decoded_f32 = Vec::new();
    for (idx, af) in aac_frames.iter().enumerate() {
        let pkt = Packet::new(
            0,
            Timestamp::new(idx as i64 * 1024),
            SymDuration::new(1024),
            af.data.clone().into_boxed_slice(),
        );
        let audio = aac_dec.decode(&pkt).expect("symphonia AAC decode packet");
        decoded_f32.clear();
        audio.copy_to_vec_interleaved::<f32>(&mut decoded_f32);
        for &s in &decoded_f32 {
            assert!(s.is_finite(), "decoded AAC sample must be finite");
            aac_sum_sq += f64::from(s) * f64::from(s);
            aac_samples += 1;
        }
    }
    let aac_rms = (aac_sum_sq / aac_samples.max(1) as f64).sqrt();
    assert!(
        aac_rms > 0.05,
        "decoded AAC-LC must contain real audio energy, got RMS={aac_rms}"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
