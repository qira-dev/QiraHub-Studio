//! Golden snapshot and Unicode/BiDi ergonomics tests for `qhs-subtitle`
//! (`plan/05_ROADMAP_PHASES.md` Phase 5 exit criterion).

use std::fs;

use qhs_core::{
    NllbLangCode, Script,
    contracts::{MasterSegment, MasterTranscript, WordSpan},
};
use qhs_subtitle::{
    AssStyleConfig, CueConfig, JobTelemetry, LRI, PDI, RLI, SubtitleError, TrackTelemetry,
    UTF8_BOM, display_width, render_ass, render_dual_ass, render_dual_srt, render_dual_vtt,
    render_json_telemetry, render_srt, render_vtt, segment_master, segment_translated,
    write_subtitle_file,
};
use qhs_translate::{TranslatedSegment, TranslatedTrackSegments};

fn sample_master_en() -> MasterTranscript {
    let words_text = [
        ("Welcome", 1_000, 1_400),
        ("to", 1_400, 1_550),
        ("QiraHub", 1_550, 2_050),
        ("Studio", 2_050, 2_500),
        ("for", 2_500, 2_700),
        ("fast", 2_700, 3_050),
        ("offline", 3_050, 3_500),
        ("subtitles", 3_500, 4_100),
        ("across", 4_100, 4_500),
        ("every", 4_500, 4_850),
        ("platform", 4_850, 5_400),
        ("today.", 5_400, 6_000),
    ];
    let words: Vec<WordSpan> = words_text
        .iter()
        .map(|&(w, s, e)| WordSpan {
            word: w.to_owned(),
            start_ms: s,
            end_ms: e,
            prob: 0.96,
        })
        .collect();

    MasterTranscript {
        segments: vec![MasterSegment {
            id: 0,
            start_ms: 1_000,
            end_ms: 6_000,
            detected_lang: "en".parse().unwrap(),
            lang_prob: 0.99,
            text:
                "Welcome to QiraHub Studio for fast offline subtitles across every platform today."
                    .to_owned(),
            words,
        }],
    }
}

fn make_track(tag: &str, text: &str, start_ms: u64, end_ms: u64) -> TranslatedTrackSegments {
    TranslatedTrackSegments {
        target_lang: NllbLangCode::from_tag(tag).unwrap(),
        segments: vec![TranslatedSegment {
            id: 0,
            start_ms,
            end_ms,
            detected_lang: "en".parse().unwrap(),
            source_text: "Welcome to QiraHub Studio today.".to_owned(),
            translated_text: text.to_owned(),
        }],
    }
}

#[test]
fn golden_en_srt_vtt_ass_and_word_splitting() {
    let master = sample_master_en();
    let cfg = CueConfig::default();
    let cues = segment_master(&master, &cfg);

    // 81 chars > 2*42=84? Actually 81 <= 84, let's verify every line <= 42 cols, <= 2 lines, >= 800ms.
    assert!(!cues.is_empty());
    for i in 0..cues.len() {
        assert!(cues[i].lines.len() <= 2);
        for line in &cues[i].lines {
            assert!(display_width(line) <= 42, "line too wide: {line}");
            assert!(!line.contains(RLI));
        }
        assert!(cues[i].end_ms - cues[i].start_ms >= 800);
        if i + 1 < cues.len() {
            assert!(cues[i + 1].start_ms >= cues[i].end_ms + 40);
        }
    }

    let srt = render_srt(&cues, false);
    assert!(!srt.starts_with(UTF8_BOM));
    assert!(srt.contains("1\n00:00:01,000 --> 00:00:06,000\n"));

    let srt_bom = render_srt(&cues, true);
    assert!(srt_bom.starts_with(UTF8_BOM));

    let vtt = render_vtt(&cues);
    assert!(vtt.starts_with("WEBVTT\n\n"));
    assert!(vtt.contains("00:00:01.000 --> 00:00:06.000\n"));

    let ass = render_ass(&cues, Some(Script::Latn), &AssStyleConfig::default());
    assert!(ass.contains("[Script Info]\n"));
    assert!(ass.contains("PlayResX: 1920\nPlayResY: 1080\n"));
    assert!(ass.contains("Dialogue: 0,0:00:01.00,0:00:06.00,Default,,0,0,0,,"));
}

#[test]
fn golden_bn_bengali_conjuncts_and_formats() {
    let bn_text = "\u{FEFF}কিরা-হাব স্টুডিও আজ অত্যন্ত দক্ষতার সঙ্গে অফলাইনে সাবটাইটেল তৈরি করে।";
    let track = make_track("ben_Beng", bn_text, 1_000, 5_500);
    let cues = segment_translated(&track, None, &CueConfig::default());

    assert!(!cues.is_empty());
    for cue in &cues {
        assert!(cue.lines.len() <= 2);
        for line in &cue.lines {
            assert!(display_width(line) <= 42);
            assert!(!line.starts_with('\u{09CD}'));
            assert!(!line.ends_with('\u{09CD}'));
            assert!(!line.contains(UTF8_BOM));
            assert!(!line.contains(RLI));
        }
    }

    let srt = render_srt(&cues, false);
    let vtt = render_vtt(&cues);
    let ass = render_ass(&cues, Some(Script::Beng), &AssStyleConfig::default());

    assert!(srt.contains("অত্যন্ত") && srt.contains("দক্ষতার"));
    assert!(vtt.starts_with("WEBVTT\n\n"));
    assert!(ass.contains("Dialogue: 0,0:00:01.00,0:00:05.50,Default,,0,0,0,,"));
}

#[test]
fn golden_ar_rtl_bidi_isolates_and_formats() {
    let ar_text = "مرحبا بكم في QiraHub 2026 عبر https://qira.dev اليوم";
    let track = make_track("arb_Arab", ar_text, 2_000, 6_200);
    let cues = segment_translated(&track, None, &CueConfig::default());
    assert_eq!(cues.len(), 1);

    let srt = render_srt(&cues, false);
    let vtt = render_vtt(&cues);
    let ass = render_ass(&cues, Some(Script::Arab), &AssStyleConfig::default());

    for line in &cues[0].lines {
        assert!(line.starts_with(RLI));
        assert!(line.ends_with(PDI));
    }
    let joined = cues[0].text_multiline();
    assert!(joined.contains(&format!("{LRI}QiraHub{PDI}")));
    assert!(joined.contains(&format!("{LRI}2026{PDI}")));
    assert!(joined.contains(&format!("{LRI}https://qira.dev{PDI}")));

    assert!(srt.contains("00:00:02,000 --> 00:00:06,200"));
    assert!(vtt.contains("00:00:02.000 --> 00:00:06.200"));
    assert!(ass.contains(",54,178\n"));
}

#[test]
fn golden_zh_cjk_spaceless_2x_width_and_formats() {
    let zh_text = "这是一个专门为跨平台离线字幕生成引擎准备的中文长句测试样本。";
    let track = make_track("zho_Hans", zh_text, 500, 4_800);
    let cues = segment_translated(&track, None, &CueConfig::default());

    assert!(!cues.is_empty());
    for cue in &cues {
        assert!(cue.lines.len() <= 2);
        for line in &cue.lines {
            assert!(display_width(line) <= 42, "CJK line overflow: {line}");
        }
    }

    let srt = render_srt(&cues, false);
    let vtt = render_vtt(&cues);
    let ass = render_ass(&cues, Some(Script::Hans), &AssStyleConfig::default());

    assert!(srt.contains("00:00:00,500 --> 00:00:04,800"));
    assert!(vtt.starts_with("WEBVTT\n\n"));
    assert!(ass.contains("Dialogue: 0,0:00:00.50,0:00:04.80,Default,,0,0,0,,"));
}

#[test]
fn golden_dual_and_json_telemetry_across_languages() {
    let master = sample_master_en();
    let cfg = CueConfig::default();
    let orig_cues = segment_master(&master, &cfg);

    let bn_track = make_track("ben_Beng", "আজ কিরা-হাব স্টুডিও চলছে।", 1_000, 6_000);
    let ar_track = make_track("arb_Arab", "مرحبا بكم في QiraHub اليوم", 1_000, 6_000);
    let zh_track = make_track("zho_Hans", "欢迎使用跨平台离线字幕引擎。", 1_000, 6_000);

    let bn_cues = segment_translated(&bn_track, Some(&master), &cfg);
    let ar_cues = segment_translated(&ar_track, Some(&master), &cfg);
    let zh_cues = segment_translated(&zh_track, Some(&master), &cfg);

    let dual_srt = render_dual_srt(&bn_cues, &orig_cues, true, false);
    assert!(dual_srt.contains("আজ কিরা-হাব স্টুডিও চলছে।"));
    assert!(dual_srt.contains("Welcome to QiraHub Studio"));

    let dual_vtt = render_dual_vtt(&bn_cues, &orig_cues, true);
    assert!(dual_vtt.starts_with("WEBVTT\n\n"));

    let dual_ass = render_dual_ass(
        &bn_cues,
        Some(Script::Beng),
        &orig_cues,
        Some(Script::Latn),
        true,
        &AssStyleConfig::default(),
    );
    assert!(dual_ass.contains("Style: Target,"));
    assert!(dual_ass.contains("Style: Original,"));
    assert!(dual_ass.contains("{\\rOriginal}"));

    let telemetry = JobTelemetry {
        master,
        tracks: vec![
            TrackTelemetry {
                lang: NllbLangCode::from_tag("eng_Latn").unwrap(),
                cues: orig_cues,
                no_speech_prob: Some(0.02),
                rtf: Some(0.18),
            },
            TrackTelemetry {
                lang: bn_track.target_lang,
                cues: bn_cues,
                no_speech_prob: Some(0.02),
                rtf: Some(0.18),
            },
            TrackTelemetry {
                lang: ar_track.target_lang,
                cues: ar_cues,
                no_speech_prob: Some(0.02),
                rtf: Some(0.18),
            },
            TrackTelemetry {
                lang: zh_track.target_lang,
                cues: zh_cues,
                no_speech_prob: Some(0.02),
                rtf: Some(0.18),
            },
        ],
    };

    let json = render_json_telemetry(&telemetry).unwrap();
    let parsed: JobTelemetry = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed, telemetry);
}

#[test]
fn non_destructive_writer_refuses_overwrite_unless_enabled() {
    let dir = std::env::temp_dir().join(format!("qhs-sub-write-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let path = dir.join("out.srt");

    write_subtitle_file(&path, "first", false).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), "first");

    let err = write_subtitle_file(&path, "second", false).unwrap_err();
    assert!(matches!(err, SubtitleError::AlreadyExists { .. }));
    assert_eq!(fs::read_to_string(&path).unwrap(), "first");

    write_subtitle_file(&path, "second", true).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), "second");

    let _ = fs::remove_dir_all(&dir);
}
