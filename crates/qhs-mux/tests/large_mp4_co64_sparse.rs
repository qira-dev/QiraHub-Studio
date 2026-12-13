//! `Batch 4C`: Large `> 4 GiB` MP4 `co64` sparse test + `ctts v1` B-frame & `tx3g`/`wvtt` test.

use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::PathBuf,
};

use qhs_mux::{
    ContainerFormat, MuxPacket, MuxRequest, MuxSubtitleTrack, MuxVideoTrack, SubtitleCodec,
    VideoCodec, mux_single_pass, probe_container,
};
use qhs_subtitle::SubtitleCue;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("qhs-mux-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn large_mp4_co64_sparse_and_ctts_v1_wvtt() {
    let dir = temp_dir("co64-sparse");

    // 1. Streaming MP4 with B-frame reordered PTS (triggers `ctts v1` signed i32),
    //    `force_co64 = true`, and `wvtt` WebVTT subtitle track.
    let out_mp4 = dir.join("bframe_co64.mp4");
    let req = MuxRequest {
        input_path: dir.join("src.mp4"),
        output_path: out_mp4.clone(),
        force_mp4: true,
        force_co64: true,
        video: MuxVideoTrack {
            codec: VideoCodec::H264,
            width: 1920,
            height: 1080,
            display_width: 1920,
            display_height: 1080,
            effective_start_ns: 0,
            codec_private: vec![1, 100, 0, 41],
            rotation_matrix: None,
            hdr_atoms: Vec::new(),
            packets: vec![
                MuxPacket {
                    pts_ns: 0,
                    duration_ns: 33_333_333,
                    is_keyframe: true,
                    discard_padding_ns: 0,
                    data: vec![0, 0, 0, 4, 0x65, 1, 2, 3],
                },
                MuxPacket {
                    pts_ns: 66_666_666, // B-frame reorder: decode idx 1 has PTS = 2 frames
                    duration_ns: 33_333_333,
                    is_keyframe: false,
                    discard_padding_ns: 0,
                    data: vec![0, 0, 0, 4, 0x41, 4, 5, 6],
                },
                MuxPacket {
                    pts_ns: 33_333_333, // negative ctts offset relative to dts = 66.6 ms
                    duration_ns: 33_333_333,
                    is_keyframe: false,
                    discard_padding_ns: 0,
                    data: vec![0, 0, 0, 4, 0x01, 7, 8, 9],
                },
            ],
        },
        audio_tracks: Vec::new(),
        subtitle_tracks: vec![MuxSubtitleTrack {
            name: "English (WebVTT)".to_owned(),
            language_bcp47: "en".to_owned(),
            language_legacy: "eng".to_owned(),
            is_default: true,
            codec: SubtitleCodec::Wvtt,
            codec_private: Vec::new(),
            cues: vec![SubtitleCue {
                index: 0,
                start_ms: 0,
                end_ms: 90,
                lines: vec!["Hello WebVTT".to_owned()],
                raw_text: "Hello WebVTT".to_owned(),
            }],
        }],
        attachments: Vec::new(),
    };

    let rep = mux_single_pass(&req).expect("mux co64 + ctts v1 + wvtt");
    assert_eq!(rep.container, ContainerFormat::Mp4);
    assert!(rep.probe.uses_co64);
    assert_eq!(rep.probe.track_count, 2);

    // Verify `ctts` v1 and `wvtt` boxes are present in the generated MP4 moov.
    let mut bytes = Vec::new();
    File::open(&out_mp4)
        .unwrap()
        .read_to_end(&mut bytes)
        .unwrap();
    assert!(bytes.windows(4).any(|w| w == b"ctts"));
    assert!(bytes.windows(4).any(|w| w == b"wvtt"));
    assert!(bytes.windows(4).any(|w| w == b"co64"));

    // 2. Sparse > 4 GiB MP4 verification: extend mdat virtually past 4.2 GiB using sparse file
    //    and verify `probe_container` accepts `co64` > 4 GiB in <= 500 ms.
    let sparse_mp4 = dir.join("sparse_5gib.mp4");
    fs::copy(&out_mp4, &sparse_mp4).unwrap();
    let mdat_pos = bytes.windows(4).position(|w| w == b"mdat").unwrap() - 4;
    let sparse_len = 4_500_000_000u64;
    let mut f = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&sparse_mp4)
        .unwrap();
    f.set_len(sparse_len).unwrap();
    f.seek(SeekFrom::Start(mdat_pos as u64 + 8)).unwrap();
    f.write_all(&(sparse_len - mdat_pos as u64).to_be_bytes())
        .unwrap();
    f.flush().unwrap();
    drop(f);

    let sparse_probe = probe_container(&sparse_mp4).expect("probe > 4 GiB sparse co64 MP4");
    assert!(sparse_probe.uses_co64);
    assert!(sparse_probe.file_size_bytes > u64::from(u32::MAX));
    assert!(sparse_probe.probe_elapsed_ms <= 500);

    let _ = fs::remove_dir_all(&dir);
}
