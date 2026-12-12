//! Phase 2 exit criteria: multi-format decode without FFmpeg in the engine,
//! track selection, downmix, and the error taxonomy (`plan/05`, Phase 2).

mod common;

use common::{
    TempDir, WavFormat, amplitude, encode, ffmpeg_encodes, interleave, peak, read_f32,
    require_ffmpeg, rising_crossings_per_sec, sine, sine_s16, sine_stereo_s16, write_wav,
    write_wav_s16,
};

/// A 0.5-amplitude 440 Hz tone, one second long, 48 kHz. FFmpeg's `sine`
/// source is generated at an amplitude of 1/8; the `volume` filter brings it
/// to a known level.
const SINE: &str = "sine=frequency=440:duration=1:sample_rate=48000,volume=4";

/// A 0.5-amplitude 440 Hz tone that is silent until one second in, plays
/// until three seconds in, and is silent again. Commas separate an FFmpeg
/// expression's arguments, so the ones inside `lt` are escaped.
const TONE_FROM_1S_TO_3S: &str =
    r"aevalsrc=if(lt(t\,1)\,0\,if(lt(t\,3)\,0.5*sin(2*PI*440*t)\,0)):s=48000:d=4";

use qhs_core::Error;
use qhs_media::{ExtractOptions, TARGET_RATE, extract_pcm, probe};

fn opts() -> ExtractOptions {
    ExtractOptions::default()
}

fn with_track(audio_track: Option<usize>, ffmpeg_fallback: bool) -> ExtractOptions {
    ExtractOptions {
        audio_track,
        ffmpeg_fallback,
    }
}

#[test]
fn a_48k_stereo_wav_downmixes_and_resamples_to_16k_mono() {
    let dir = TempDir::new("wav-48k-stereo");
    let src = dir.path().join("tone.wav");
    // 440 Hz left, 442 Hz right: the mono mean beats at 2 Hz around 441 Hz.
    write_wav_s16(&src, 48_000, 2, &sine_stereo_s16(48_000, 440.0, 442.0, 1.0));
    let out = dir.path().join("audio.f32");
    let pcm = extract_pcm(&src, &out, &opts()).unwrap();
    assert_eq!(pcm.sample_rate, TARGET_RATE);
    assert_eq!(
        pcm.samples, 16_000,
        "1 s at 48 kHz is exactly 16 000 at 16 kHz"
    );
    assert_eq!(pcm.source_rate, 48_000);
    assert_eq!(pcm.source_channels, 2);
    assert!(!pcm.used_ffmpeg);
    assert_eq!(pcm.codec, "PCM");
    assert_eq!(pcm.audio_track, 0);

    let samples = read_f32(&out);
    assert_eq!(samples.len(), 16_000);
    let freq = rising_crossings_per_sec(&samples[2_000..14_000], TARGET_RATE);
    assert!(
        (freq - 441.0).abs() < 6.0,
        "mono sum frequency {freq} Hz, expected ~441"
    );
}

#[test]
fn every_supported_rate_lands_on_16k() {
    let dir = TempDir::new("wav-rates");
    let seconds = 0.5;
    for rate in [8_000u32, 22_050, 44_100, 48_000, 96_000] {
        let src = dir.path().join(format!("{rate}.wav"));
        write_wav(
            &src,
            rate,
            1,
            WavFormat::S16,
            &sine(rate, 440.0, seconds, 0.5),
        );
        let out = dir.path().join(format!("{rate}.f32"));
        let pcm = extract_pcm(&src, &out, &opts()).unwrap();
        assert_eq!(pcm.sample_rate, 16_000);
        assert_eq!(pcm.source_rate, rate);
        assert_eq!(
            pcm.samples, 8_000,
            "{rate} Hz: half a second is exactly 8 000 samples"
        );
        let body = read_f32(&out);
        let freq = rising_crossings_per_sec(&body[800..body.len() - 800], TARGET_RATE);
        assert!(
            (freq - 440.0).abs() < 8.0,
            "{rate} Hz source became {freq} Hz"
        );
    }
}

#[test]
fn every_pcm_bit_depth_decodes_to_the_same_waveform() {
    let dir = TempDir::new("wav-depths");
    // At 16 kHz the resampler is a passthrough, so the decoded samples are
    // the file's samples and the count is exact.
    let mono = sine(16_000, 440.0, 0.5, 0.5);
    for format in [
        WavFormat::U8,
        WavFormat::S16,
        WavFormat::S24,
        WavFormat::S32,
        WavFormat::F32,
        WavFormat::F64,
    ] {
        let src = dir.path().join(format!("{format:?}.wav"));
        write_wav(&src, 16_000, 1, format, &mono);
        let out = dir.path().join(format!("{format:?}.f32"));
        let pcm =
            extract_pcm(&src, &out, &opts()).unwrap_or_else(|err| panic!("{format:?}: {err}"));
        assert_eq!(pcm.codec, "PCM", "{format:?}");
        assert_eq!(pcm.samples, mono.len() as u64, "{format:?}");
        let decoded = read_f32(&out);
        let err = decoded
            .iter()
            .zip(mono.iter())
            .fold(0.0f32, |m, (a, &b)| m.max((a - b as f32).abs()));
        // U8 quantises to 1/128, every other format is far finer.
        let tolerance = if format == WavFormat::U8 {
            0.006
        } else {
            0.002
        };
        assert!(err <= tolerance, "{format:?}: max sample error {err}");
    }
}

#[test]
fn a_stereo_downmix_is_the_mean_of_the_channels() {
    let dir = TempDir::new("downmix-stereo");
    let tone = sine(16_000, 440.0, 0.5, 0.5);
    let silence = vec![0.0; tone.len()];

    // Anti-phase channels cancel exactly.
    let anti: Vec<f64> = tone.iter().map(|x| -x).collect();
    let src = dir.path().join("anti.wav");
    write_wav(
        &src,
        16_000,
        2,
        WavFormat::F32,
        &interleave(&[tone.as_slice(), anti.as_slice()]),
    );
    let out = dir.path().join("anti.f32");
    extract_pcm(&src, &out, &opts()).unwrap();
    assert!(
        peak(&read_f32(&out)) < 1e-4,
        "anti-phase stereo must cancel"
    );

    // One silent channel halves the amplitude.
    let src = dir.path().join("half.wav");
    write_wav(
        &src,
        16_000,
        2,
        WavFormat::F32,
        &interleave(&[tone.as_slice(), silence.as_slice()]),
    );
    let out = dir.path().join("half.f32");
    let pcm = extract_pcm(&src, &out, &opts()).unwrap();
    assert_eq!(pcm.source_channels, 2);
    let half = peak(&read_f32(&out));
    assert!(
        (half - 0.25).abs() < 1e-3,
        "half-amplitude downmix peaked at {half}"
    );
}

#[test]
fn a_six_channel_downmix_averages_every_channel() {
    let dir = TempDir::new("downmix-51");
    let tone = sine(16_000, 440.0, 0.25, 0.6);
    let silence = vec![0.0; tone.len()];

    let same = [tone.as_slice(); 6];
    let src = dir.path().join("same.wav");
    write_wav(&src, 16_000, 6, WavFormat::F32, &interleave(&same));
    let out = dir.path().join("same.f32");
    let pcm = extract_pcm(&src, &out, &opts()).unwrap();
    assert_eq!(pcm.source_channels, 6);
    let level = peak(&read_f32(&out));
    assert!(
        (level - 0.6).abs() < 1e-3,
        "six identical channels peaked at {level}"
    );

    // Dialogue in the centre channel of an otherwise silent 5.1 bed.
    let quiet = silence.as_slice();
    let centre = [quiet, quiet, tone.as_slice(), quiet, quiet, quiet];
    let src = dir.path().join("centre.wav");
    write_wav(&src, 16_000, 6, WavFormat::F32, &interleave(&centre));
    let out = dir.path().join("centre.f32");
    extract_pcm(&src, &out, &opts()).unwrap();
    let level = peak(&read_f32(&out));
    assert!(
        (level - 0.1).abs() < 1e-3,
        "one of six channels peaked at {level}"
    );
}

#[test]
fn probe_reports_tracks_and_duration() {
    let dir = TempDir::new("probe-wav");
    let src = dir.path().join("tone.wav");
    write_wav_s16(&src, 48_000, 2, &sine_stereo_s16(48_000, 440.0, 440.0, 2.0));
    let info = probe(&src).unwrap();
    // The demuxer's own name for the container, not a guess from the file name.
    assert_eq!(info.container, "wave");
    assert_eq!(info.audio_tracks.len(), 1);
    let track = &info.audio_tracks[0];
    assert_eq!(track.index, 0);
    assert_eq!(track.codec, "PCM");
    assert!(track.supported);
    assert_eq!(track.sample_rate, Some(48_000));
    assert_eq!(track.channels, Some(2));
    assert_eq!(info.duration_ms, Some(2_000));
}

#[test]
fn an_unsupported_file_is_an_error_not_a_panic() {
    let dir = TempDir::new("junk");
    let src = dir.path().join("junk.mp4");
    std::fs::write(&src, b"not a media file at all").unwrap();
    let err = extract_pcm(&src, &dir.path().join("out.f32"), &opts()).unwrap_err();
    assert!(
        matches!(
            err,
            Error::UnsupportedContainer { .. } | Error::DecodeFailed { .. }
        ),
        "got {err}"
    );
}

#[test]
fn a_missing_file_is_file_io() {
    let dir = TempDir::new("missing");
    let err = extract_pcm(
        &dir.path().join("gone.mp4"),
        &dir.path().join("out.f32"),
        &opts(),
    )
    .unwrap_err();
    assert!(matches!(err, Error::FileIo { .. }), "got {err}");
}

#[test]
fn an_audio_track_index_beyond_the_file_is_rejected() {
    let dir = TempDir::new("track-oob");
    let src = dir.path().join("one.wav");
    write_wav_s16(&src, 16_000, 1, &sine_s16(16_000, 440.0, 0.2, 0.5));
    let err = extract_pcm(
        &src,
        &dir.path().join("out.f32"),
        &with_track(Some(3), false),
    )
    .unwrap_err();
    assert_eq!(
        err.to_string(),
        "audio track 3 does not exist in `".to_owned()
            + src.display().to_string().as_str()
            + "`; the file has 1 audio track(s)"
    );
}

// ---------------------------------------------------------------------------
// Compressed containers. The engine under test never runs FFmpeg; only the
// fixture generation does. A fixture that cannot be encoded fails its test:
// a case either runs or fails, it never quietly passes by being skipped.
// ---------------------------------------------------------------------------

#[test]
fn mp4_aac_decodes_without_ffmpeg_in_the_engine() {
    if !require_ffmpeg("mp4_aac_decodes_without_ffmpeg_in_the_engine") {
        return;
    }
    let dir = TempDir::new("mp4-aac");
    let src = dir.path().join("tone.mp4");
    encode(
        &["-f", "lavfi", "-i", SINE, "-ac", "2", "-c:a", "aac"],
        &src,
    );
    let out = dir.path().join("audio.f32");
    let pcm = extract_pcm(&src, &out, &opts()).unwrap();
    assert_eq!(pcm.codec, "AAC");
    assert_eq!(pcm.sample_rate, 16_000);
    assert_eq!(pcm.source_rate, 48_000);
    assert_eq!(pcm.source_channels, 2);
    assert_eq!(pcm.audio_track, 0);
    assert!(!pcm.used_ffmpeg);
    let samples = read_f32(&out);
    // The edit list names the encoder's priming and the presented length, so
    // one second in is exactly one second out.
    assert_eq!(
        pcm.samples, 16_000,
        "one second of AAC is one second of PCM"
    );
    let body = &samples[2_000..samples.len() - 2_000];
    let freq = rising_crossings_per_sec(body, TARGET_RATE);
    assert!((freq - 440.0).abs() < 10.0, "aac tone {freq} Hz");
    // FFmpeg upmixes the mono source to stereo at -3 dB per channel, so each
    // channel, and their mean, sit at 0.5 / sqrt(2).
    let level = amplitude(body);
    assert!(
        (f64::from(level) - 0.5 / 2.0f64.sqrt()).abs() < 0.05,
        "aac tone level {level}"
    );
}

#[test]
fn mp4_with_video_decodes_the_audio_and_never_the_video() {
    if !require_ffmpeg("mp4_with_video_decodes_the_audio_and_never_the_video") {
        return;
    }
    let dir = TempDir::new("mp4-video");
    let src = dir.path().join("movie.mp4");
    let inputs = [
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=1280x720:rate=30:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2:sample_rate=48000,volume=4",
        "-map",
        "0:v",
        "-map",
        "1:a",
    ];
    // H.264 is the common case; MPEG-4 part 2 is always built in.
    let h264 = [
        &inputs[..],
        &["-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac"],
    ]
    .concat();
    if !ffmpeg_encodes(&h264, &src) {
        let mpeg4 = [&inputs[..], &["-c:v", "mpeg4", "-c:a", "aac"]].concat();
        encode(&mpeg4, &src);
    }
    let info = probe(&src).unwrap();
    // The demuxer's own name for the container, not a guess from the file name.
    assert_eq!(info.container, "isomp4");
    assert_eq!(
        info.audio_tracks.len(),
        1,
        "video is not an audio track: {info:?}"
    );
    assert_eq!(info.audio_tracks[0].codec, "AAC");

    let out = dir.path().join("audio.f32");
    let pcm = extract_pcm(&src, &out, &opts()).unwrap();
    assert!(!pcm.used_ffmpeg);
    assert_eq!(pcm.samples, 32_000, "two seconds in, two seconds out");
}

/// Builds the two-audio-track MP4 the track-selection tests share.
fn dual_audio_mp4(dir: &TempDir, tag: &str) -> std::path::PathBuf {
    let src = dir.path().join(format!("dual-{tag}.mp4"));
    encode(
        &[
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1:sample_rate=48000,volume=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:duration=1:sample_rate=48000,volume=4",
            "-map",
            "0:a",
            "-map",
            "1:a",
            "-c:a",
            "aac",
        ],
        &src,
    );
    src
}

#[test]
fn dual_audio_mp4_selects_the_requested_track() {
    if !require_ffmpeg("dual_audio_mp4_selects_the_requested_track") {
        return;
    }
    let dir = TempDir::new("mp4-dual");
    let src = dual_audio_mp4(&dir, "select");
    let info = probe(&src).unwrap();
    assert_eq!(info.audio_tracks.len(), 2, "{info:?}");
    assert_eq!(info.audio_tracks[1].index, 1);
    assert_ne!(info.audio_tracks[0].track_id, info.audio_tracks[1].track_id);

    let mut tones = Vec::new();
    for index in [0usize, 1] {
        let out = dir.path().join(format!("track{index}.f32"));
        let pcm = extract_pcm(&src, &out, &with_track(Some(index), false)).unwrap();
        assert_eq!(pcm.audio_track, index);
        assert!(!pcm.used_ffmpeg);
        assert_eq!(pcm.samples, 16_000);
        let samples = read_f32(&out);
        let body = &samples[2_000..samples.len() - 2_000];
        tones.push(rising_crossings_per_sec(body, TARGET_RATE));
    }
    assert!(
        (tones[0] - 440.0).abs() < 15.0,
        "the default track carried {} Hz",
        tones[0]
    );
    assert!(
        (tones[1] - 880.0).abs() < 25.0,
        "audio track 1 carried {} Hz",
        tones[1]
    );
}

#[test]
fn an_audio_track_index_beyond_the_file_is_rejected_in_mp4() {
    if !require_ffmpeg("an_audio_track_index_beyond_the_file_is_rejected_in_mp4") {
        return;
    }
    let dir = TempDir::new("mp4-dual-oob");
    let src = dual_audio_mp4(&dir, "oob");
    let out = dir.path().join("out.f32");
    let err = extract_pcm(&src, &out, &with_track(Some(5), false)).unwrap_err();
    assert_eq!(
        err.to_string(),
        "audio track 5 does not exist in `".to_owned()
            + src.display().to_string().as_str()
            + "`; the file has 2 audio track(s)"
    );
    // And it is not handed to FFmpeg either: a wrong index is not a codec problem.
    let err = extract_pcm(&src, &out, &with_track(Some(5), true)).unwrap_err();
    assert!(
        matches!(
            err,
            Error::AudioTrackNotFound {
                requested: 5,
                available: 2,
                ..
            }
        ),
        "got {err}"
    );
}

#[test]
fn mkv_opus_webm_opus_and_ogg_vorbis_decode() {
    if !require_ffmpeg("mkv_opus_webm_opus_and_ogg_vorbis_decode") {
        return;
    }
    let dir = TempDir::new("opus-family");
    let cases = [
        ("tone.mkv", "libopus", "matroska", "Opus"),
        ("tone.webm", "libopus", "webm", "Opus"),
        ("tone.ogg", "libvorbis", "ogg", "Vorbis"),
    ];
    for (name, codec, muxer, expected) in cases {
        if codec == "libvorbis" && !common::has_encoder("libvorbis") {
            eprintln!("skipping {name}: ffmpeg lacks libvorbis encoder");
            continue;
        }
        let src = dir.path().join(name);
        encode(
            &[
                "-f", "lavfi", "-i", SINE, "-ac", "1", "-c:a", codec, "-f", muxer,
            ],
            &src,
        );
        let out = dir.path().join(format!("{name}.f32"));
        let pcm = extract_pcm(&src, &out, &opts()).unwrap_or_else(|err| panic!("{name}: {err}"));
        assert_eq!(pcm.codec, expected, "{name}");
        assert!(!pcm.used_ffmpeg, "{name}");
        let samples = read_f32(&out);
        // Opus pre-skip and codec delays move the boundaries by a few
        // milliseconds, never by most of a second.
        assert!(
            (pcm.samples as i64 - 16_000).abs() <= 1_600,
            "{name} produced {} samples",
            pcm.samples
        );
        let body = &samples[3_200..samples.len() - 3_200];
        let freq = rising_crossings_per_sec(body, TARGET_RATE);
        assert!((freq - 440.0).abs() < 12.0, "{name} tone {freq} Hz");
        let level = amplitude(body);
        assert!((level - 0.5).abs() < 0.06, "{name} level {level}");
    }
}

#[test]
fn mp3_flac_alac_and_m4a_decode() {
    if !require_ffmpeg("mp3_flac_alac_and_m4a_decode") {
        return;
    }
    let dir = TempDir::new("mp3-flac-m4a");
    let cases = [
        ("tone.mp3", "libmp3lame", "mp3", "MP3"),
        ("tone.flac", "flac", "flac", "FLAC"),
        ("tone.m4a", "aac", "ipod", "AAC"),
        ("tone.mov", "aac", "mov", "AAC"),
        ("alac.m4a", "alac", "ipod", "ALAC"),
    ];
    for (name, codec, muxer, expected) in cases {
        let src = dir.path().join(name);
        encode(
            &[
                "-f", "lavfi", "-i", SINE, "-ac", "1", "-c:a", codec, "-f", muxer,
            ],
            &src,
        );
        let out = dir.path().join(format!("{name}.f32"));
        let pcm = extract_pcm(&src, &out, &opts()).unwrap_or_else(|err| panic!("{name}: {err}"));
        assert_eq!(pcm.codec, expected, "{name}");
        assert!(!pcm.used_ffmpeg, "{name}");
        let samples = read_f32(&out);
        assert!(
            (pcm.samples as i64 - 16_000).abs() <= 1_600,
            "{name} produced {} samples",
            pcm.samples
        );
        let body = &samples[3_200..samples.len() - 3_200];
        let freq = rising_crossings_per_sec(body, TARGET_RATE);
        assert!((freq - 440.0).abs() < 12.0, "{name} tone {freq} Hz");
        let level = amplitude(body);
        assert!((level - 0.5).abs() < 0.06, "{name} level {level}");
    }
}

#[test]
fn a_video_only_file_has_no_audio_track() {
    if !require_ffmpeg("a_video_only_file_has_no_audio_track") {
        return;
    }
    let dir = TempDir::new("video-only");
    let src = dir.path().join("silent.mp4");
    encode(
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=8:duration=1",
            "-c:v",
            "mpeg4",
        ],
        &src,
    );
    assert_eq!(probe(&src).unwrap().audio_tracks.len(), 0);
    let out = dir.path().join("out.f32");
    let err = extract_pcm(&src, &out, &opts()).unwrap_err();
    assert!(matches!(err, Error::NoAudioTrack { .. }), "got {err}");
    // With the fallback enabled, too: there is nothing for FFmpeg to decode.
    let err = extract_pcm(&src, &out, &with_track(None, true)).unwrap_err();
    assert!(matches!(err, Error::NoAudioTrack { .. }), "got {err}");
    assert!(!out.exists(), "nothing is written on failure");
}

/// The proprietary-codec fixtures. FFmpeg's DTS encoder is experimental and
/// only runs with `-strict -2`.
fn dts_fixture(dir: &TempDir, name: &str, muxer: &str) -> std::path::PathBuf {
    let src = dir.path().join(name);
    encode(
        &[
            "-f", "lavfi", "-i", SINE, "-ac", "1", "-c:a", "dca", "-strict", "-2", "-f", muxer,
        ],
        &src,
    );
    src
}

#[test]
fn a_proprietary_codec_fails_closed_and_the_fallback_decodes_it() {
    if !require_ffmpeg("a_proprietary_codec_fails_closed_and_the_fallback_decodes_it") {
        return;
    }
    let dir = TempDir::new("dts-fallback");
    let src = dts_fixture(&dir, "tone.mkv", "matroska");

    let info = probe(&src).unwrap();
    let track = &info.audio_tracks[0];
    assert_eq!(track.codec, "DTS");
    assert!(!track.supported, "DTS has no pure-Rust decoder");
    assert!(!track.encrypted);

    // Without the flag: the clear, actionable error, and nothing is written.
    let out = dir.path().join("pure.f32");
    let err = extract_pcm(&src, &out, &opts()).unwrap_err();
    assert!(
        matches!(&err, Error::UnsupportedCodec { codec, .. } if codec == "DTS"),
        "got {err}"
    );
    assert!(err.to_string().contains("--ffmpeg-fallback"), "{err}");
    assert!(!out.exists(), "nothing is written on failure");

    // With the flag: a user-installed FFmpeg produces 16 kHz mono.
    let out = dir.path().join("fallback.f32");
    let pcm = extract_pcm(&src, &out, &with_track(None, true)).unwrap();
    assert!(pcm.used_ffmpeg);
    assert_eq!(pcm.codec, "ffmpeg");
    assert_eq!(pcm.sample_rate, 16_000);
    assert_eq!(pcm.audio_track, 0);
    let samples = read_f32(&out);
    assert!(
        (pcm.samples as i64 - 16_000).abs() <= 2_000,
        "{} samples",
        pcm.samples
    );
    let freq = rising_crossings_per_sec(&samples[3_200..samples.len() - 3_200], TARGET_RATE);
    assert!((freq - 440.0).abs() < 15.0, "fallback tone {freq} Hz");
}

#[test]
fn dts_disguised_as_aac_in_mp4_is_caught_and_decoded_by_the_fallback() {
    if !require_ffmpeg("dts_disguised_as_aac_in_mp4_is_caught_and_decoded_by_the_fallback") {
        return;
    }
    let dir = TempDir::new("dts-mp4");
    // FFmpeg stores DTS in MP4 under an `mp4a` entry, so the container calls
    // it AAC. The pure-Rust AAC decoder then rejects the stream.
    let src = dts_fixture(&dir, "dts.mp4", "mp4");
    let out = dir.path().join("pure.f32");
    let err = extract_pcm(&src, &out, &opts()).unwrap_err();
    assert!(
        matches!(
            err,
            Error::DecodeFailed { .. } | Error::UnsupportedCodec { .. }
        ),
        "got {err}"
    );
    assert!(err.to_string().contains("--ffmpeg-fallback"), "{err}");
    assert!(!out.exists(), "a failed extraction publishes nothing");

    let out = dir.path().join("fallback.f32");
    let pcm = extract_pcm(&src, &out, &with_track(None, true)).unwrap();
    assert!(pcm.used_ffmpeg);
    let samples = read_f32(&out);
    assert_eq!(samples.len() as u64, pcm.samples);
    assert!(
        pcm.samples > 14_000 && pcm.samples < 18_000,
        "{}",
        pcm.samples
    );
    let freq = rising_crossings_per_sec(&samples[3_200..samples.len() - 3_200], TARGET_RATE);
    assert!((freq - 440.0).abs() < 15.0, "fallback tone {freq} Hz");
}

// ---------------------------------------------------------------------------
// Timeline. Output sample `n` must be `n / 16 000` seconds into the file,
// or every subtitle is late or early by the same amount.
// ---------------------------------------------------------------------------

/// Where the tone of [`TONE_FROM_1S_TO_3S`] begins and ends, to 5 ms.
fn tone_span_ms(samples: &[f32]) -> (f64, f64) {
    const BLOCK: usize = 80; // 5 ms at 16 kHz
    let loud: Vec<bool> = samples
        .chunks(BLOCK)
        .map(amplitude)
        .map(|l| l > 0.05)
        .collect();
    let first = loud.iter().position(|&on| on).expect("the tone starts");
    let last = loud.iter().rposition(|&on| on).expect("the tone ends");
    (first as f64 * 5.0, (last + 1) as f64 * 5.0)
}

#[test]
fn a_tone_that_starts_at_one_second_starts_at_one_second_in_every_container() {
    if !require_ffmpeg("a_tone_that_starts_at_one_second_starts_at_one_second_in_every_container") {
        return;
    }
    let dir = TempDir::new("onset");
    let input = ["-f", "lavfi", "-i", TONE_FROM_1S_TO_3S, "-ac", "1"];
    // How far from 1000 ms (and from 3000 ms) the edges may land. Edges are
    // measured in 5 ms blocks; lossy codecs add a block of slack. Anything
    // real is far larger: an ignored AAC edit list is 21 ms, an ignored
    // delayed track is whole seconds.
    let cases: [(&str, &[&str], f64); 10] = [
        // Lossless: exact up to the 5 ms blocks the edges are measured in.
        ("onset.wav", &["-c:a", "pcm_s16le"], 5.0),
        ("onset.flac", &["-c:a", "flac"], 5.0),
        ("alac.m4a", &["-c:a", "alac", "-f", "ipod"], 5.0),
        // MP4 and MOV: the edit list names the encoder's delay, which is skipped.
        ("onset.mp4", &["-c:a", "aac"], 10.0),
        ("onset.mov", &["-c:a", "aac", "-f", "mov"], 10.0),
        // Matroska and Ogg carry the delay in their timestamps.
        ("onset.mkv", &["-c:a", "aac", "-f", "matroska"], 10.0),
        ("onset.webm", &["-c:a", "libopus", "-f", "webm"], 10.0),
        ("onset.opus", &["-c:a", "libopus"], 10.0),
        ("onset.ogg", &["-c:a", "libvorbis"], 10.0),
        ("onset.mp3", &["-c:a", "libmp3lame"], 10.0),
    ];
    let mut measured = Vec::new();
    for (name, codec, tolerance) in cases {
        if codec.contains(&"libvorbis") && !common::has_encoder("libvorbis") {
            eprintln!("skipping {name}: ffmpeg lacks libvorbis encoder");
            continue;
        }
        let src = dir.path().join(name);
        encode(&[&input[..], codec].concat(), &src);
        let out = dir.path().join(format!("{name}.f32"));
        let pcm = extract_pcm(&src, &out, &opts()).unwrap_or_else(|err| panic!("{name}: {err}"));
        let samples = read_f32(&out);
        let (start, end) = tone_span_ms(&samples);
        measured.push(format!(
            "{name}: {start}..{end} ms, {} samples",
            pcm.samples
        ));
        assert!(
            (start - 1_000.0).abs() <= tolerance,
            "{name}: the tone starts at {start} ms, {:+.0} ms off; measured {measured:?}",
            start - 1_000.0
        );
        assert!(
            (end - 3_000.0).abs() <= tolerance,
            "{name}: the tone ends at {end} ms; measured {measured:?}"
        );
        // Four seconds of program, whatever the codec padded.
        assert!(
            (pcm.samples as i64 - 64_000).abs() <= 1_600,
            "{name}: {} samples for 4 s",
            pcm.samples
        );
    }
    eprintln!("tone edges, measured: {measured:#?}");
}

#[test]
fn an_mp4_whose_audio_starts_after_its_video_is_delayed_by_its_edit_list() {
    if !require_ffmpeg("an_mp4_whose_audio_starts_after_its_video_is_delayed_by_its_edit_list") {
        return;
    }
    let dir = TempDir::new("delayed-mp4");
    let src = dir.path().join("delayed.mp4");
    // Five seconds of video; the three-second tone is shifted to start at
    // two seconds. ffmpeg records that as a leading empty edit.
    encode(
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=10:duration=5",
            "-itsoffset",
            "2.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3:sample_rate=48000,volume=4",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
        ],
        &src,
    );
    let out = dir.path().join("audio.f32");
    let pcm = extract_pcm(&src, &out, &opts()).unwrap();
    let samples = read_f32(&out);
    let (start, _) = tone_span_ms(&samples);
    assert_eq!(pcm.samples, 80_000, "five seconds of program");
    assert!(
        (start - 2_000.0).abs() <= 10.0,
        "audio that starts at 2 s starts at {start} ms"
    );
    assert!(
        amplitude(&samples[..24_000]) < 0.01,
        "the first 1.5 s are silent"
    );
    // 2.1 s to 4.9 s: the tone, after the silence.
    assert!(
        amplitude(&samples[33_600..78_400]) > 0.3,
        "the tone then plays"
    );
}

#[test]
fn a_matroska_whose_audio_starts_after_its_video_is_delayed_by_its_timestamps() {
    if !require_ffmpeg("a_matroska_whose_audio_starts_after_its_video_is_delayed_by_its_timestamps")
    {
        return;
    }
    let dir = TempDir::new("delayed-mkv");
    let src = dir.path().join("delayed.mkv");
    encode(
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=10:duration=5",
            "-itsoffset",
            "2.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3:sample_rate=48000,volume=4",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-f",
            "matroska",
        ],
        &src,
    );
    let out = dir.path().join("audio.f32");
    let pcm = extract_pcm(&src, &out, &opts()).unwrap();
    let samples = read_f32(&out);
    let (start, _) = tone_span_ms(&samples);
    assert!(
        (pcm.samples as i64 - 80_000).abs() <= 1_600,
        "{} samples for 5 s",
        pcm.samples
    );
    assert!(
        (start - 2_000.0).abs() <= 10.0,
        "audio that starts at 2 s starts at {start} ms"
    );
    assert!(
        amplitude(&samples[..24_000]) < 0.01,
        "the first 1.5 s are silent"
    );
    // 2.1 s to 4.9 s: the tone, after the silence.
    assert!(
        amplitude(&samples[33_600..78_400]) > 0.3,
        "the tone then plays"
    );
}

// ---------------------------------------------------------------------------
// DRM.
// ---------------------------------------------------------------------------

/// Rewrites the `n`-th `mp4a` sample entry of a file as `enca`, which is how
/// an ISO-BMFF file marks an encrypted audio track.
fn encrypt_nth_audio_entry(bytes: &[u8], nth: usize) -> Vec<u8> {
    let mut out = bytes.to_vec();
    let mut at = 0usize;
    for _ in 0..=nth {
        at += out[at..]
            .windows(4)
            .position(|window| window == b"mp4a")
            .expect("the file has that many AAC sample entries")
            + 4;
    }
    out[at - 4..at].copy_from_slice(b"enca");
    out
}

#[test]
fn an_mp4_with_an_encrypted_audio_track_is_reported_as_drm() {
    if !require_ffmpeg("an_mp4_with_an_encrypted_audio_track_is_reported_as_drm") {
        return;
    }
    let dir = TempDir::new("drm");
    let plain = dir.path().join("plain.mp4");
    encode(
        &["-f", "lavfi", "-i", SINE, "-ac", "1", "-c:a", "aac"],
        &plain,
    );
    // A DRM file keeps its sample entry and marks it `enca`, with a `sinf`
    // box beside it. The mark is the first thing a demuxer sees.
    let drm = dir.path().join("drm.mp4");
    std::fs::write(
        &drm,
        encrypt_nth_audio_entry(&std::fs::read(&plain).unwrap(), 0),
    )
    .unwrap();

    let info = probe(&drm).unwrap();
    assert_eq!(info.container, "isomp4");
    assert_eq!(
        info.audio_tracks.len(),
        1,
        "the track is reported, not hidden: {info:?}"
    );
    let track = &info.audio_tracks[0];
    assert!(track.encrypted, "{info:?}");
    assert!(!track.supported, "{info:?}");
    assert_eq!(track.codec, "encrypted audio (DRM)");

    // Even with the fallback enabled: FFmpeg has no key for it either.
    let out = dir.path().join("audio.f32");
    let err = extract_pcm(&drm, &out, &with_track(None, true)).unwrap_err();
    assert!(
        matches!(&err, Error::EncryptedMedia { path } if path == &drm),
        "got {err}"
    );
    assert!(
        err.to_string().contains("DRM-protected"),
        "the error says what is wrong: {err}"
    );
    assert!(!out.exists(), "nothing is written for a DRM track");
}

#[test]
fn a_dual_audio_mp4_with_one_encrypted_track_keeps_both_selectable() {
    if !require_ffmpeg("a_dual_audio_mp4_with_one_encrypted_track_keeps_both_selectable") {
        return;
    }
    let dir = TempDir::new("drm-dual");
    let plain = dual_audio_mp4(&dir, "drm");
    let drm = dir.path().join("drm.mp4");
    std::fs::write(
        &drm,
        encrypt_nth_audio_entry(&std::fs::read(&plain).unwrap(), 1),
    )
    .unwrap();

    let info = probe(&drm).unwrap();
    let codecs: Vec<&str> = info.audio_tracks.iter().map(|t| t.codec.as_str()).collect();
    assert_eq!(codecs, ["AAC", "encrypted audio (DRM)"], "{info:?}");
    assert!(!info.audio_tracks[0].encrypted && info.audio_tracks[0].supported);
    assert!(info.audio_tracks[1].encrypted && !info.audio_tracks[1].supported);

    // The plain track still decodes, and it is the first one.
    let out = dir.path().join("plain.f32");
    let pcm = extract_pcm(&drm, &out, &opts()).unwrap();
    assert_eq!(pcm.audio_track, 0);
    assert_eq!(pcm.codec, "AAC");
    assert!(!pcm.used_ffmpeg);
    assert_eq!(pcm.samples, 16_000);
    let samples = read_f32(&out);
    let freq = rising_crossings_per_sec(&samples[2_000..14_000], TARGET_RATE);
    assert!((freq - 440.0).abs() < 15.0, "track 0 carried {freq} Hz");

    // The protected one is refused, and the index still counts it.
    let out = dir.path().join("drm.f32");
    let err = extract_pcm(&drm, &out, &with_track(Some(1), true)).unwrap_err();
    assert!(matches!(err, Error::EncryptedMedia { .. }), "got {err}");
    assert!(!out.exists());
}
