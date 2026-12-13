//! `Batch 4C`: `0`-audio AI video (`p2_232`) + dubbed Opus track mux anchored to `video_pts_0`.

use std::{fs, path::PathBuf};

use qhs_dub::build_opus_head;
use qhs_mux::{
    AudioCodec, ContainerFormat, MuxAudioTrack, MuxPacket, MuxRequest, MuxVideoTrack, VideoCodec,
    mux_single_pass,
};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("qhs-mux-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn ai_zero_audio_video_muxes_with_dubbed_opus_anchored_to_video_pts0() {
    let dir = temp_dir("ai-zero-audio");
    let out_mkv = dir.join("ai_dubbed.mkv");

    // Simulate a 0-audio AI-generated video (3 seconds @ 30 fps) with video_pts_0 = 20 ms
    let video_packets: Vec<MuxPacket> = (0..90)
        .map(|i| MuxPacket {
            pts_ns: (i as u64) * 33_333_333,
            duration_ns: 33_333_333,
            is_keyframe: i % 30 == 0,
            discard_padding_ns: 0,
            data: vec![0x65, (i & 0xFF) as u8, 0x11, 0x22],
        })
        .collect();

    // 150 Opus frames (20 ms each = 3.0s) matching exact video duration
    let opus_packets: Vec<MuxPacket> = (0..150)
        .map(|i| MuxPacket {
            pts_ns: (i as u64) * 20_000_000,
            duration_ns: 20_000_000,
            is_keyframe: true,
            discard_padding_ns: if i == 149 { 5_000_000 } else { 0 },
            data: vec![0xFC, 0x01, 0x02, 0x03],
        })
        .collect();

    let req = MuxRequest {
        input_path: dir.join("ai_silent.mp4"),
        output_path: out_mkv,
        force_mp4: false,
        force_co64: false,
        video: MuxVideoTrack {
            codec: VideoCodec::H264,
            width: 1280,
            height: 720,
            display_width: 1280,
            display_height: 720,
            effective_start_ns: 20_000_000, // anchored to video_pts_0
            codec_private: vec![1, 100, 0, 31],
            rotation_matrix: None,
            hdr_atoms: Vec::new(),
            packets: video_packets,
        },
        audio_tracks: vec![MuxAudioTrack {
            name: "Bengali (AI Dub)".to_owned(),
            language_bcp47: "bn".to_owned(),
            language_legacy: "ben".to_owned(),
            is_default: true,
            codec: AudioCodec::Opus,
            sample_rate: 48_000,
            channels: 2,
            codec_delay_ns: 6_500_000,
            seek_pre_roll_ns: 80_000_000,
            priming_samples: 0,
            codec_private: build_opus_head(2, 312, 48_000).to_vec(),
            packets: opus_packets,
        }],
        subtitle_tracks: Vec::new(),
        attachments: Vec::new(),
    };

    let report = mux_single_pass(&req).expect("mux 0-audio AI video + dubbed Opus");
    assert_eq!(report.container, ContainerFormat::Mkv);
    assert_eq!(report.probe.track_count, 2);
    assert!(report.probe.monotonic_pts);
    assert!(report.probe.max_sync_drift_ms <= 40.0);

    let _ = fs::remove_dir_all(&dir);
}
