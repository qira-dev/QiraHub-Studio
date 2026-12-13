use std::path::PathBuf;

use qhs_dub::{
    AAC_PRIMING_SAMPLES, AudioQualityProfile, OPUS_CODEC_DELAY_NS, OPUS_PRE_SKIP,
    OPUS_SEEK_PRE_ROLL_NS, build_aac_lc_audio_specific_config, build_opus_head,
    encode_aac_lc_stereo, encode_opus_stereo_vbr,
};
use qhs_mux::{
    AudioCodec, ContainerFormat, MAX_PROBE_BUDGET_MS, MuxAttachment, MuxAudioTrack, MuxError,
    MuxPacket, MuxRequest, MuxSubtitleTrack, MuxVideoTrack, SubtitleCodec, VideoCodec,
    encode_ebml_vint, mux_single_pass, probe_container,
};
use qhs_subtitle::CueConfig;

fn make_sample_video(duration_ms: u64) -> MuxVideoTrack {
    let mut packets = Vec::new();
    let mut t_ms = 0u64;
    let mut idx = 0u64;
    while t_ms < duration_ms {
        packets.push(MuxPacket {
            pts_ns: t_ms * 1_000_000,
            duration_ns: 40_000_000,
            is_keyframe: idx.is_multiple_of(25),
            discard_padding_ns: 0,
            data: vec![0x00, 0x00, 0x00, 0x04, 0x65, 0x88, 0x84, (idx & 0xFF) as u8],
        });
        t_ms += 1_000; // Sparse 1s steps across 10s to test i16 Cluster split guard (delta > 30_000 ticks)
        idx += 1;
    }
    MuxVideoTrack {
        codec: VideoCodec::H264,
        width: 1920,
        height: 1080,
        display_width: 1920,
        display_height: 1080,
        effective_start_ns: 0,
        codec_private: vec![
            0x01, 0x64, 0x00, 0x28, 0xFF, 0xE1, 0x00, 0x04, 0x67, 0x64, 0x00, 0x28,
        ],
        rotation_matrix: Some([0, 0x0001_0000, 0, -0x0001_0000, 0, 0, 0, 0, 0x4000_0000]),
        hdr_atoms: vec![(
            "colr".to_owned(),
            b"nclx\x00\x09\x00\x10\x00\x09\x00".to_vec(),
        )],
        packets,
    }
}

#[test]
fn muxes_251_tracks_single_pass_mkv_and_passes_500ms_self_probe() {
    // Verify 2-byte VINT encoding for TrackNumber >= 127
    let mut vint_126 = Vec::new();
    encode_ebml_vint(126, &mut vint_126);
    assert_eq!(vint_126, vec![0x80 | 126]);

    let mut vint_127 = Vec::new();
    encode_ebml_vint(127, &mut vint_127);
    assert_eq!(vint_127, vec![0x40, 127]);

    let mut vint_251 = Vec::new();
    encode_ebml_vint(251, &mut vint_251);
    assert_eq!(vint_251, vec![0x40, 251]);

    // 1 Video + 50 Opus Audio + 200 (0-FD RAM) Subtitles = 251 tracks!
    let pcm = vec![0.15f32; 48_000 * 2]; // 1s stereo
    let opus_pkts = encode_opus_stereo_vbr(&pcm, AudioQualityProfile::Standard).expect("opus");
    let opus_head = build_opus_head(2, OPUS_PRE_SKIP, 48_000).to_vec();

    let mut audio_tracks = Vec::with_capacity(50);
    for i in 0..50 {
        let packets: Vec<MuxPacket> = (0..451)
            .map(|p_idx| {
                let op = &opus_pkts[p_idx % opus_pkts.len()];
                MuxPacket {
                    pts_ns: (p_idx as u64) * 20_000_000,
                    duration_ns: 20_000_000,
                    is_keyframe: true,
                    discard_padding_ns: if p_idx == 450 {
                        op.discard_padding_ns
                    } else {
                        0
                    },
                    data: op.data.clone(),
                }
            })
            .collect();
        audio_tracks.push(MuxAudioTrack {
            name: if i == 0 {
                "English (Original)".to_owned()
            } else {
                format!("Track {i} (AI Dub)")
            },
            language_bcp47: if i == 0 {
                "en".to_owned()
            } else {
                "bn".to_owned()
            },
            language_legacy: if i == 0 {
                "eng".to_owned()
            } else {
                "ben".to_owned()
            },
            // Deliberately set true on i==0 and i==1 to verify muxer enforces FlagDefault=1 on <= 1 track!
            is_default: i <= 1,
            codec: AudioCodec::Opus,
            sample_rate: 48_000,
            channels: 2,
            codec_delay_ns: OPUS_CODEC_DELAY_NS,
            seek_pre_roll_ns: OPUS_SEEK_PRE_ROLL_NS,
            priming_samples: 0,
            codec_private: opus_head.clone(),
            packets,
        });
    }

    let ass_header = b"[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize\nStyle: Default,Arial,48\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n".to_vec();
    let _cfg = CueConfig::default();

    let mut subtitle_tracks = Vec::with_capacity(200);
    for i in 0..200 {
        let is_ass = i % 2 == 0;
        subtitle_tracks.push(MuxSubtitleTrack {
            name: format!("Sub {i}"),
            language_bcp47: if i == 0 {
                "en".to_owned()
            } else {
                "bn".to_owned()
            },
            language_legacy: if i == 0 {
                "eng".to_owned()
            } else {
                "ben".to_owned()
            },
            is_default: i == 0,
            codec: if is_ass {
                SubtitleCodec::Ass
            } else {
                SubtitleCodec::SrtUtf8
            },
            codec_private: if is_ass {
                ass_header.clone()
            } else {
                Vec::new()
            },
            cues: vec![
                qhs_subtitle::SubtitleCue {
                    index: 1,
                    start_ms: 500,
                    end_ms: 2_500,
                    lines: vec!["Hello world".to_owned()],
                    raw_text: "Hello world".to_owned(),
                },
                qhs_subtitle::SubtitleCue {
                    index: 2,
                    start_ms: 7_500,
                    end_ms: 9_500,
                    lines: vec!["Second cue after cluster split".to_owned()],
                    raw_text: "Second cue after cluster split".to_owned(),
                },
            ],
        });
    }

    let tmp_dir = std::env::temp_dir().join("qhs_phase11_251_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let out_req = tmp_dir.join("movie_251.mp4"); // Request .mp4 with >4 tracks + Opus + ASS -> policy defaults to .mkv!

    let req = MuxRequest {
        input_path: PathBuf::from("/nonexistent/source_input.mp4"),
        output_path: out_req,
        force_mp4: false,
        force_co64: false,
        video: make_sample_video(10_000),
        audio_tracks,
        subtitle_tracks,
        attachments: vec![MuxAttachment {
            file_name: "NotoSans.ttf".to_owned(),
            mime_type: "application/x-truetype-font".to_owned(),
            data: vec![0x00, 0x01, 0x00, 0x00, 0x4E, 0x6F, 0x74, 0x6F],
        }],
    };

    let report = mux_single_pass(&req).expect("251-track single-pass mux");
    assert_eq!(report.container, ContainerFormat::Mkv);
    assert!(!report.warnings.is_empty());
    assert_eq!(report.probe.track_count, 251);
    assert!(report.probe.unique_track_ids);
    assert_eq!(report.probe.cluster_i16_overflows, 0);
    assert!(report.probe.monotonic_pts);
    assert_eq!(report.probe.default_audio_tracks, 1);
    assert!(report.probe.valid_bcp47_tags);
    assert!(report.probe.codec_private_ok);
    assert!(
        report.probe.probe_elapsed_ms <= MAX_PROBE_BUDGET_MS,
        "probe took {} ms (> 500 ms)",
        report.probe.probe_elapsed_ms
    );

    // Fail-closed guard: output_path == input_path MUST error!
    let mut bad_req = req;
    bad_req.output_path = bad_req.input_path.clone();
    assert!(matches!(
        mux_single_pass(&bad_req),
        Err(MuxError::SameInputOutputPath(_))
    ));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn fast_start_co64_mp4_muxes_and_passes_probe() {
    let pcm = vec![0.1f32; 48_000 * 2];
    let aac_frames = encode_aac_lc_stereo(&pcm, AudioQualityProfile::Standard).expect("aac");
    let asc = build_aac_lc_audio_specific_config(48_000, 2).to_vec();

    let tmp_dir = std::env::temp_dir().join("qhs_phase11_mp4_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let out_mp4 = tmp_dir.join("fast_start_co64.mp4");

    let req = MuxRequest {
        input_path: PathBuf::from("/nonexistent/src.mp4"),
        output_path: out_mp4.clone(),
        force_mp4: true,
        force_co64: true,
        video: make_sample_video(2_000),
        audio_tracks: vec![MuxAudioTrack {
            name: "English (AAC)".to_owned(),
            language_bcp47: "en".to_owned(),
            language_legacy: "eng".to_owned(),
            is_default: true,
            codec: AudioCodec::AacLc,
            sample_rate: 48_000,
            channels: 2,
            codec_delay_ns: 0,
            seek_pre_roll_ns: 0,
            priming_samples: AAC_PRIMING_SAMPLES,
            codec_private: asc,
            packets: aac_frames
                .iter()
                .enumerate()
                .map(|(idx, f)| MuxPacket {
                    pts_ns: (idx as u64) * 21_333_333,
                    duration_ns: 21_333_333,
                    is_keyframe: true,
                    discard_padding_ns: 0,
                    data: f.data.clone(),
                })
                .collect(),
        }],
        subtitle_tracks: Vec::new(),
        attachments: Vec::new(),
    };

    let report = mux_single_pass(&req).expect("fast-start co64 mp4 mux");
    assert_eq!(report.container, ContainerFormat::Mp4);
    assert_eq!(report.probe.track_count, 2);
    assert!(report.probe.uses_co64);
    assert!(report.probe.probe_elapsed_ms <= MAX_PROBE_BUDGET_MS);

    let re_probe = probe_container(&out_mp4).expect("re-probe mp4");
    assert!(re_probe.uses_co64);
    assert_eq!(re_probe.default_audio_tracks, 1);
    assert!(re_probe.unique_track_ids);
    assert!(re_probe.monotonic_pts);
    assert!(re_probe.valid_bcp47_tags);
    assert!(re_probe.codec_private_ok);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn probe_catches_mkv_head_tail_drift_and_mp4_non_monotonic_stts() {
    let tmp_dir = std::env::temp_dir().join("qhs_batch5_probe_regression");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // 1. MKV with 500ms head/tail drift between video (1s) and audio (2s) must fail probe.
    let pcm = vec![0.1f32; 48_000 * 2];
    let opus_pkts = encode_opus_stereo_vbr(&pcm, AudioQualityProfile::Standard).expect("opus");
    let opus_head = build_opus_head(2, OPUS_PRE_SKIP, 48_000).to_vec();
    let drift_packets: Vec<MuxPacket> = (0..100)
        .map(|p_idx| {
            let op = &opus_pkts[p_idx % opus_pkts.len()];
            MuxPacket {
                pts_ns: (p_idx as u64) * 20_000_000,
                duration_ns: 20_000_000,
                is_keyframe: true,
                discard_padding_ns: 0,
                data: op.data.clone(),
            }
        })
        .collect();
    let drift_mkv = tmp_dir.join("drift.mkv");
    let drift_req = MuxRequest {
        input_path: PathBuf::from("/nonexistent/src_drift.mp4"),
        output_path: drift_mkv,
        force_mp4: false,
        force_co64: false,
        video: make_sample_video(1_000),
        audio_tracks: vec![MuxAudioTrack {
            name: "Audio".to_owned(),
            language_bcp47: "en".to_owned(),
            language_legacy: "eng".to_owned(),
            is_default: true,
            codec: AudioCodec::Opus,
            sample_rate: 48_000,
            channels: 2,
            codec_delay_ns: OPUS_CODEC_DELAY_NS,
            seek_pre_roll_ns: OPUS_SEEK_PRE_ROLL_NS,
            priming_samples: 0,
            codec_private: opus_head,
            packets: drift_packets,
        }],
        subtitle_tracks: Vec::new(),
        attachments: Vec::new(),
    };
    let drift_err = mux_single_pass(&drift_req).expect_err("must reject >50ms sync drift");
    assert!(
        drift_err.to_string().contains("sync drift"),
        "unexpected error: {drift_err}"
    );

    // 2. MP4 with patched zero-delta stts entry must fail probe_container.
    let aac_frames = encode_aac_lc_stereo(&pcm, AudioQualityProfile::Standard).expect("aac");
    let asc = build_aac_lc_audio_specific_config(48_000, 2).to_vec();
    let mp4_path = tmp_dir.join("bad_stts.mp4");
    let mp4_req = MuxRequest {
        input_path: PathBuf::from("/nonexistent/src_stts.mp4"),
        output_path: mp4_path.clone(),
        force_mp4: true,
        force_co64: false,
        video: make_sample_video(2_000),
        audio_tracks: vec![MuxAudioTrack {
            name: "English".to_owned(),
            language_bcp47: "en".to_owned(),
            language_legacy: "eng".to_owned(),
            is_default: true,
            codec: AudioCodec::AacLc,
            sample_rate: 48_000,
            channels: 2,
            codec_delay_ns: 0,
            seek_pre_roll_ns: 0,
            priming_samples: AAC_PRIMING_SAMPLES,
            codec_private: asc,
            packets: aac_frames
                .iter()
                .enumerate()
                .map(|(idx, f)| MuxPacket {
                    pts_ns: (idx as u64) * 21_333_333,
                    duration_ns: 21_333_333,
                    is_keyframe: true,
                    discard_padding_ns: 0,
                    data: f.data.clone(),
                })
                .collect(),
        }],
        subtitle_tracks: Vec::new(),
        attachments: Vec::new(),
    };
    mux_single_pass(&mp4_req).expect("initial valid mp4");
    let mut bytes = std::fs::read(&mp4_path).expect("read mp4");
    if let Some(pos) = bytes.windows(4).position(|w| w == b"stts") {
        // stts payload: version/flags(4) + count(4) + sample_count(4) + sample_delta(4)
        let delta_off = pos + 4 + 8 + 4;
        bytes[delta_off..delta_off + 4].copy_from_slice(&0u32.to_be_bytes());
        std::fs::write(&mp4_path, &bytes).expect("write patched mp4");
        let err = probe_container(&mp4_path).expect_err("must reject zero-delta stts");
        assert!(
            err.to_string().contains("non-monotonic PTS"),
            "unexpected error: {err}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
