//! Phase 9 integration tests: Config-driven `Single` / `SpecialistChain`,
//! `QualityCritic` (max 3 retry, LID interjection guard, source leakage, cosine >= 0.72,
//! clipping, best-attempt fallback), adapter-driven number normalization, deterministic
//! `BLAKE3` seed, Joint-Stereo `WSOLA` (440 Hz + Dirac impulse), and `dub/wal.jsonl` resume.

use std::{
    f32::consts::PI,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

use qhs_core::NllbLangCode;
use qhs_dsp_vad::{
    DUB_SAMPLE_RATE, ProsodyContour, WsolaConfig, WsolaScratch, wsola_stretch_stereo,
};
use qhs_dub::providers::{TranslatorProvider, TtsProvider};
use qhs_dub::{
    CanonicalPlate, CriticAnalyzer, DefaultCriticAnalyzer, DubLanguageConfig, DubMode, DubSegment,
    StemPaths, VoiceProfile, deterministic_dub_seed, dub_plate_language, evaluate_dub_attempt,
    has_multiword_source_leakage, normalize_numbers_if_needed, prepare_tts_text,
};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("qhs-p9-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct MockTranslator {
    condense_calls: AtomicUsize,
}

impl TranslatorProvider for MockTranslator {
    fn target_tts_normalizes_numbers(&self) -> bool {
        false
    }

    fn translate_dub_line(
        &self,
        segment: &DubSegment,
        _target_lang: NllbLangCode,
        max_syllables: Option<usize>,
    ) -> qhs_dub::Result<String> {
        self.condense_calls.fetch_add(1, Ordering::Relaxed);
        if max_syllables.is_some_and(|m| m <= 8) {
            Ok("সংক্ষিপ্ত অনুবাদ [laughter]".to_owned())
        } else {
            Ok(format!("অনুবাদ {} 2026 [laughter]", segment.id))
        }
    }
}

struct MockTts {
    calls: AtomicUsize,
    fail_first_two_with_clipping: bool,
}

impl TtsProvider for MockTts {
    fn supports_paralinguistic_tags(&self) -> bool {
        false
    }

    fn synthesize(
        &self,
        _text: &str,
        _target_lang: NllbLangCode,
        _speaker: &VoiceProfile,
        _seed: u64,
    ) -> qhs_dub::Result<Vec<f32>> {
        let idx = self.calls.fetch_add(1, Ordering::Relaxed);
        let frames = DUB_SAMPLE_RATE as usize; // 1.0s
        let amp = if self.fail_first_two_with_clipping && idx < 2 {
            0.995 // triggers >= -0.1 dBFS clipping guard
        } else {
            0.30
        };
        let mut out = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let v = amp * (2.0 * PI * 440.0 * (i as f32) / (DUB_SAMPLE_RATE as f32)).sin();
            out.push(v);
            out.push(v);
        }
        Ok(out)
    }
}

struct WrongLidAnalyzer;

impl CriticAnalyzer for WrongLidAnalyzer {
    fn detect_spoken_lang(
        &self,
        _stereo_48k: &[f32],
        _target_lang: NllbLangCode,
    ) -> Option<NllbLangCode> {
        Some(NllbLangCode::from_tag("eng_Latn").unwrap())
    }

    fn extract_speaker_embedding(&self, _stereo_48k: &[f32]) -> Vec<f32> {
        vec![0.4, 0.35]
    }
}

#[test]
fn specialist_chain_retries_on_clipping_and_resumes_wal() {
    let dir = temp_dir("specialist");
    let en = NllbLangCode::from_iso("en").unwrap().iso639_1().unwrap();
    let bn = NllbLangCode::from_tag("ben_Beng").unwrap();

    let plate = CanonicalPlate {
        schema_version: 1,
        job_key: [0x11u8; 32],
        sample_rate: DUB_SAMPLE_RATE,
        track0_effective_start_ns: 0,
        video_duration_ns: 3_000_000_000,
        stems: StemPaths {
            dialogue_wav: dir.join("d.wav"),
            music_wav: dir.join("m.wav"),
            sfx_nature_wav: dir.join("s.wav"),
            music_bleed_db_est: -30.0,
        },
        speakers: vec![VoiceProfile {
            speaker_id: 0,
            ref_clip_wav: None,
            ref_duration_ms: 0,
            uses_neutral_fallback: true,
            mean_f0_hz: Some(150.0),
            embedding: vec![0.5, 0.212],
        }],
        segments: vec![
            DubSegment {
                id: 0,
                speaker_id: 0,
                overlap_group_id: None,
                start_ms: 0,
                end_ms: 1_000,
                source_lang: en,
                source_text: "Hello world 2026 [laughter]".to_owned(),
                paralinguistic_tags: Vec::new(),
                prosody: ProsodyContour {
                    lufs_100ms: vec![-18.0; 10],
                    f0_hz_100ms: vec![Some(150.0); 10],
                    crest_factor_db: 12.0,
                    speech_rate_sps: 3.5,
                    rt60_seconds: 0.25,
                },
                is_singing: false,
            },
            DubSegment {
                id: 1,
                speaker_id: 0,
                overlap_group_id: None,
                start_ms: 1_500,
                end_ms: 2_500,
                source_lang: en,
                source_text: "Singing chorus".to_owned(),
                paralinguistic_tags: Vec::new(),
                prosody: ProsodyContour {
                    lufs_100ms: vec![-16.0; 10],
                    f0_hz_100ms: vec![Some(220.0); 10],
                    crest_factor_db: 10.0,
                    speech_rate_sps: 2.0,
                    rt60_seconds: 0.30,
                },
                is_singing: true, // guarded unless dub_songs = true
            },
        ],
        overlap_groups: Vec::new(),
    };

    let cfg = DubLanguageConfig {
        target_lang: bn,
        mode: DubMode::SpecialistChain,
        dub_songs: false,
        dub_dir: dir.join("dub"),
    };

    let tr = MockTranslator {
        condense_calls: AtomicUsize::new(0),
    };
    let tts = MockTts {
        calls: AtomicUsize::new(0),
        fail_first_two_with_clipping: true,
    };

    let outs = dub_plate_language(&plate, &cfg, &tr, &tts, None, &DefaultCriticAnalyzer).unwrap();
    // Singing segment skipped, spoken segment succeeded on 3rd attempt (after 2 clipped attempts)
    assert_eq!(outs.len(), 1);
    assert_eq!(tts.calls.load(Ordering::Relaxed), 3);
    assert!(outs[0].critic_report.as_ref().unwrap().passed);
    assert!(outs[0].wav_path.is_file());
    // Paralinguistic tag stripped when TTS does not support it
    assert!(!outs[0].translated_text.contains("[laughter]"));

    // Resume call skips already-completed segment (0 new TTS calls)
    let outs2 = dub_plate_language(&plate, &cfg, &tr, &tts, None, &DefaultCriticAnalyzer).unwrap();
    assert_eq!(outs2.len(), 1);
    assert_eq!(tts.calls.load(Ordering::Relaxed), 3);
}

#[test]
fn critic_interjection_guard_leakage_seed_and_dirac_impulse_pass() {
    let bn = NllbLangCode::from_tag("ben_Beng").unwrap();

    // 1. Short interjection ("Oh!") skips LID rejection even under WrongLidAnalyzer
    let stereo_short = vec![0.25f32; (DUB_SAMPLE_RATE as usize / 2) * 2]; // 500 ms
    let rep = evaluate_dub_attempt(
        "Oh!",
        "ওহ!",
        bn,
        500,
        &stereo_short,
        DUB_SAMPLE_RATE,
        &[0.4, 0.35],
        &WrongLidAnalyzer,
    );
    assert!(
        rep.passed,
        "short interjection should skip LID rejection: {:?}",
        rep.reasons
    );

    // 2. Multi-word source leakage ignores proper nouns ("QiraHub Studio")
    assert!(!has_multiword_source_leakage(
        "Welcome to QiraHub Studio",
        "QiraHub Studio তে স্বাগতম"
    ));
    assert!(has_multiword_source_leakage(
        "this is completely untranslated english",
        "কিছুটা this is completely untranslated english বাকি"
    ));

    // 3. Adapter-driven number normalization & paralinguistic stripping
    assert_eq!(
        normalize_numbers_if_needed("Year 2026", false),
        "Year two zero two six"
    );
    assert_eq!(normalize_numbers_if_needed("Year 2026", true), "Year 2026");
    assert_eq!(
        prepare_tts_text("Hello [laughter] world", false),
        "Hello world"
    );

    // 4. Deterministic BLAKE3 seed
    let key = [0xAAu8; 32];
    assert_eq!(
        deterministic_dub_seed(&key, 1, 2, 0),
        deterministic_dub_seed(&key, 1, 2, 0)
    );
    assert_ne!(
        deterministic_dub_seed(&key, 1, 2, 0),
        deterministic_dub_seed(&key, 1, 2, 1)
    );

    // 5. Dirac impulse & zero-NaN check under WSOLA
    let mut dirac = vec![0.0f32; (DUB_SAMPLE_RATE as usize / 2) * 2];
    dirac[DUB_SAMPLE_RATE as usize / 2] = 0.8;
    dirac[DUB_SAMPLE_RATE as usize / 2 + 1] = 0.8;
    let mut scratch = WsolaScratch::default();
    let res = wsola_stretch_stereo(
        &dirac,
        (DUB_SAMPLE_RATE as usize * 45) / 100,
        0,
        WsolaConfig::default(),
        &mut scratch,
    );
    assert!(res.stereo_48k.iter().all(|x| x.is_finite()));
    assert!(res.stereo_48k.iter().any(|x| x.abs() > 0.05));
}
