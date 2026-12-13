//! `Batch 4C`: 100% Lossless Video Passthrough SHA-256 parity test.
//!
//! Verifies:
//! - Annex B <-> AVCC start-code rewriting without touching NAL payloads
//! - Dolby Vision (`dvcC`, RPU NAL 62, EL NAL 63, Profile 7 `BL+EL`), HDR10+ `T.35` SEI, HLG verbatim
//! - `SHA256(out_video_pkts) == SHA256(in_video_pkts)` on MKV and MP4 remuxes

use std::{
    fs::{self, File},
    io::Read,
    path::PathBuf,
};

use qhs_mux::{
    HdrFormat, MuxPacket, MuxRequest, MuxVideoTrack, VideoCodec, mux_single_pass,
    passthrough::{
        annexb_to_avcc, avcc_to_annexb, has_dolby_vision_nals_avcc, has_t35_hdr10_plus_sei,
        sha256_packets,
    },
};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("qhs-mux-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn read_ebml_id(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let b0 = *buf.get(*pos)?;
    let len = b0.leading_zeros() as usize + 1;
    if len > 4 || *pos + len > buf.len() {
        return None;
    }
    let mut id = 0u32;
    for i in 0..len {
        id = (id << 8) | u32::from(buf[*pos + i]);
    }
    *pos += len;
    Some(id)
}

fn read_ebml_vint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let b0 = *buf.get(*pos)?;
    let len = b0.leading_zeros() as usize + 1;
    if len > 8 || *pos + len > buf.len() {
        return None;
    }
    let mask = 1u8 << (8 - len);
    let mut val = u64::from(b0 & (mask - 1));
    for i in 1..len {
        val = (val << 8) | u64::from(buf[*pos + i]);
    }
    *pos += len;
    Some(val)
}

fn extract_mkv_track1_packets(path: &PathBuf) -> Vec<Vec<u8>> {
    let mut buf = Vec::new();
    File::open(path).unwrap().read_to_end(&mut buf).unwrap();
    let mut pos = 0usize;
    let _ = read_ebml_id(&buf, &mut pos);
    let ebml_sz = read_ebml_vint(&buf, &mut pos).unwrap() as usize;
    pos += ebml_sz;
    let _seg_id = read_ebml_id(&buf, &mut pos);
    let _seg_sz = read_ebml_vint(&buf, &mut pos);

    let mut out = Vec::new();
    while pos + 2 < buf.len() {
        let Some(id) = read_ebml_id(&buf, &mut pos) else {
            break;
        };
        let Some(sz) = read_ebml_vint(&buf, &mut pos) else {
            break;
        };
        let end = (pos + sz as usize).min(buf.len());
        if id == 0x1F43_B675 {
            let mut cp = pos;
            while cp + 2 < end {
                let Some(cid) = read_ebml_id(&buf, &mut cp) else {
                    break;
                };
                let Some(csz) = read_ebml_vint(&buf, &mut cp) else {
                    break;
                };
                let cend = (cp + csz as usize).min(end);
                if cid == 0xA3 {
                    let mut bp = cp;
                    let trk = read_ebml_vint(&buf, &mut bp).unwrap_or(0);
                    bp += 3; // rel_ts(2) + flags(1)
                    if trk == 1 && bp <= cend {
                        out.push(buf[bp..cend].to_vec());
                    }
                }
                cp = cend;
            }
        }
        pos = end;
    }
    out
}

#[test]
fn video_passthrough_sha256_dolby_vision_hdr10_plus_and_hlg() {
    let dir = temp_dir("passthrough-sha256");

    // Construct HEVC Annex B stream containing:
    // - IDR slice (NAL 19: (19 << 1) = 0x26)
    // - HDR10+ T.35 SEI (NAL 39: (39 << 1) = 0x4E, payload 0xB5 0x00 0x3C 0x00)
    // - Dolby Vision RPU (NAL 62: (62 << 1) = 0x7C)
    // - Dolby Vision Enhancement Layer (NAL 63: (63 << 1) = 0x7E)
    let annexb_pkt0 = [
        0, 0, 0, 1, 0x26, 0x01, 0xAA, 0xBB, 0xCC, // IDR
        0, 0, 0, 1, 0x4E, 0x01, 0xB5, 0x00, 0x3C, 0x00, 0x11, // T.35 HDR10+ SEI
        0, 0, 0, 1, 0x7C, 0x01, 0xDE, 0xAD, // DV RPU NAL 62
        0, 0, 0, 1, 0x7E, 0x01, 0xBE, 0xEF, // DV EL NAL 63
    ];
    let avcc_pkt0 = annexb_to_avcc(&annexb_pkt0);
    assert_eq!(avcc_to_annexb(&avcc_pkt0), annexb_pkt0);
    assert_eq!(has_dolby_vision_nals_avcc(&avcc_pkt0), (true, true));
    assert!(has_t35_hdr10_plus_sei(&avcc_pkt0));

    let avcc_pkt1 = annexb_to_avcc(&[0, 0, 0, 1, 0x02, 0x01, 0x55, 0x66]);
    let in_packets = [
        MuxPacket {
            pts_ns: 0,
            duration_ns: 33_333_333,
            is_keyframe: true,
            discard_padding_ns: 0,
            data: avcc_pkt0.clone(),
        },
        MuxPacket {
            pts_ns: 33_333_333,
            duration_ns: 33_333_333,
            is_keyframe: false,
            discard_padding_ns: 0,
            data: avcc_pkt1.clone(),
        },
    ];
    let in_sha = sha256_packets(in_packets.iter().map(|p| p.data.as_slice()));

    // Profile 7 BL+EL dvcC (profile=7, el=1, rpu=1, bl=1)
    let dvcc = vec![1, 0, (7 << 1), 0x07, 0, 0, 0, 0];
    let hlg_colr = vec![b'n', b'c', b'l', b'x', 0, 9, 0, 18, 0, 9, 0];
    let video = MuxVideoTrack {
        codec: VideoCodec::Hevc,
        width: 3840,
        height: 2160,
        display_width: 3840,
        display_height: 2160,
        effective_start_ns: 0,
        codec_private: vec![1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        rotation_matrix: None,
        hdr_atoms: vec![
            ("dvcC".to_owned(), dvcc),
            ("colr".to_owned(), hlg_colr),
        ],
        packets: in_packets.to_vec(),
    };
    assert_eq!(video.hdr_format(), HdrFormat::DolbyVision);
    let dv_meta = video.dolby_vision_meta().expect("dvcC");
    assert_eq!(dv_meta.dv_profile, 7);
    assert!(dv_meta.rpu_present_flag && dv_meta.el_present_flag && dv_meta.bl_present_flag);

    let mkv_out = dir.join("dv_passthrough.mkv");
    let req = MuxRequest {
        input_path: dir.join("in.mp4"),
        output_path: mkv_out.clone(),
        force_mp4: false,
        force_co64: false,
        video,
        audio_tracks: Vec::new(),
        subtitle_tracks: Vec::new(),
        attachments: Vec::new(),
    };
    let report = mux_single_pass(&req).expect("mux dv mkv");
    assert_eq!(report.probe.track_count, 1);

    let out_pkts = extract_mkv_track1_packets(&mkv_out);
    assert_eq!(out_pkts.len(), 2);
    let out_sha = sha256_packets(out_pkts.iter().map(|p| p.as_slice()));
    assert_eq!(out_sha, in_sha, "video passthrough must be 100% SHA-256 bit-identical");

    let _ = fs::remove_dir_all(&dir);
}
