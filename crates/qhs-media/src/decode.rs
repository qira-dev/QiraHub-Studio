//! Symphonia demux + decode (`plan/03`, section 1): pick one audio track,
//! skip every video packet, downmix to mono, resample to `16 kHz`, and keep
//! the result on the container's own timeline.

use std::{
    fs::File,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::OnceLock,
};

use qhs_core::{Error, Result};
use symphonia::core::{
    codecs::{
        audio::{AudioCodecId, AudioCodecParameters, AudioDecoderOptions, well_known},
        registry::CodecRegistry,
    },
    common::Tier,
    errors::Error as SymphoniaError,
    formats::{FormatOptions, FormatReader, Track, probe::Hint},
    io::{MediaSourceStream, MediaSourceStreamOptions},
    meta::MetadataOptions,
    packet::Packet,
    units::{Duration, TimeBase, Timestamp},
};
use symphonia::default::{get_probe, register_enabled_codecs};
use symphonia_opus::OpusDecoder;

use crate::{
    demux::bmff::{self, LeadEdit},
    resampler::{DUB_TARGET_RATE, Resampler, TARGET_RATE},
    timeline::{Placement, TimelinePacker, ticks_to_frames},
};

/// How many leading packets may be damaged before the track is given up on.
const STARTUP_FAILURE_LIMIT: usize = 64;

/// Appended to a hard decode failure, because an FFmpeg build may still be
/// able to read what the pure-Rust decoders cannot.
const FFMPEG_HINT: &str = "; re-run with `--ffmpeg-fallback` to decode it with an \
                           FFmpeg binary from `PATH`";

/// Options that change which audio stream is decoded and how failures are handled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExtractOptions {
    /// Zero-based index among the file's audio tracks. `None` selects the first.
    pub audio_track: Option<usize>,
    /// When the audio cannot be decoded in pure Rust, shell out to a
    /// user-installed `ffmpeg` instead of failing (`plan/00`, decision 10).
    ///
    /// DRM-protected audio is never handed to FFmpeg: without key material it
    /// cannot decode it either, so the clearer error is kept.
    pub ffmpeg_fallback: bool,
}

/// One audio stream of a probed file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioTrackInfo {
    /// Zero-based index among the audio tracks.
    pub index: usize,
    /// Symphonia track id, which is not the audio index.
    pub track_id: u32,
    /// Human-readable codec name.
    pub codec: String,
    /// Source sample rate, when the container declares one.
    pub sample_rate: Option<u32>,
    /// Source channel count, when the container declares one.
    pub channels: Option<usize>,
    /// Whether the pure-Rust registry can decode this track.
    pub supported: bool,
    /// Whether the container marks the track's samples as encrypted.
    pub encrypted: bool,
}

/// Container and audio-track facts, without decoding any sample.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaInfo {
    /// The demuxer's name for the container: `isomp4`, `matroska`, `ogg`,
    /// `wave`, `flac`, `mp3`, `aac`, ...
    pub container: &'static str,
    /// Every audio track, in file order.
    pub audio_tracks: Vec<AudioTrackInfo>,
    /// Duration of the first audio track as its container declares it.
    pub duration_ms: Option<u64>,
}

/// A completed `16 kHz` mono `f32le` extraction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedPcm {
    /// Path of the `f32le` file. It exists only in its complete form.
    pub path: PathBuf,
    /// Number of `f32` samples. Duration is `samples / 16_000` seconds, and
    /// sample `n` is that many seconds into the file.
    pub samples: u64,
    /// Always [`TARGET_RATE`]; present so callers do not have to remember it.
    pub sample_rate: u32,
    /// Codec that produced the audio.
    pub codec: String,
    /// Source sample rate before resampling.
    pub source_rate: u32,
    /// Source channel count before the mono downmix.
    pub source_channels: usize,
    /// Index of the decoded track among the file's audio tracks.
    pub audio_track: usize,
    /// Whether the samples came from the FFmpeg fallback rather than pure Rust.
    pub used_ffmpeg: bool,
}

/// A completed Dual-Tap extraction (`16 kHz` mono + `48 kHz` stereo `f32le`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DualTapPcm {
    /// `16 kHz` mono `f32le` stream for ASR/VAD.
    pub mono_16k: DecodedPcm,
    /// `48 kHz` stereo interleaved `[L, R, ...]` `f32le` stream for dubbing/mastering.
    pub stereo_48k: DecodedPcm,
    /// Effective post-`elst` presentation start anchor of Track 0 in nanoseconds.
    pub track0_effective_start_ns: i64,
    /// Total duration in nanoseconds.
    pub video_duration_ns: u64,
}

/// Extracts both `16 kHz` mono (`mono_out_path`) and `48 kHz` stereo (`stereo_out_path`)
/// `f32le` streams in a single demux/decode pass (`plan/08`, §1 & §3).
pub fn extract_dual_tap(
    media_path: &Path,
    mono_out_path: &Path,
    stereo_out_path: &Path,
    options: &ExtractOptions,
) -> Result<DualTapPcm> {
    extract_dual_tap_pure_rust(media_path, mono_out_path, stereo_out_path, options)
}

/// Lists the audio tracks of a media file without decoding any sample.
pub fn probe(path: &Path) -> Result<MediaInfo> {
    let opened = open(path)?;
    Ok(MediaInfo {
        container: container_of(&*opened.format),
        duration_ms: opened
            .audio
            .first()
            .and_then(|track| track_duration_ms(&*opened.format, track)),
        audio_tracks: opened.audio,
    })
}

/// Extracts the selected audio track to a `16 kHz` mono `f32le` file.
///
/// Video packets are skipped, never decoded. The output file is written
/// sequentially, so a 2.5-hour movie never pins its PCM in the heap, and it
/// appears at `out_path` only once it is complete.
pub fn extract_pcm(
    media_path: &Path,
    out_path: &Path,
    options: &ExtractOptions,
) -> Result<DecodedPcm> {
    let requested = options.audio_track.unwrap_or(0);
    match extract_pure_rust(media_path, out_path, options) {
        Ok(pcm) => Ok(pcm),
        Err(
            err @ (Error::EncryptedMedia { .. }
            | Error::NoAudioTrack { .. }
            | Error::AudioTrackNotFound { .. }),
        ) => Err(err),
        Err(err) if options.ffmpeg_fallback && ffmpeg_might_help(&err) => {
            // The user asked for the FFmpeg escape hatch; its own failure is
            // the error that matters now. FFmpeg's `0:a:n` is the same stream
            // as this engine's audio track `n`.
            crate::ffmpeg::extract(media_path, out_path, requested)
        }
        Err(err) => Err(err),
    }
}

/// Whether a failure is one an FFmpeg binary could plausibly recover from:
/// a codec or container the pure-Rust stack does not know, or a stream it
/// cannot make sense of.
fn ffmpeg_might_help(err: &Error) -> bool {
    matches!(
        err,
        Error::UnsupportedCodec { .. }
            | Error::UnsupportedContainer { .. }
            | Error::DecodeFailed { .. }
    )
}

/// A probed file: its demuxer, the audio tracks it exposes, and its edit list.
struct Opened {
    format: Box<dyn FormatReader>,
    audio: Vec<AudioTrackInfo>,
    edits: bmff::Edits,
}

/// Probes a file and lists its audio tracks.
fn open(path: &Path) -> Result<Opened> {
    let file = File::open(path)
        .map_err(|source| Error::file_io("cannot open the media file", path, source))?;
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|ext| ext.to_str()) {
        hint.with_extension(ext);
    }
    let stream = MediaSourceStream::new(Box::new(file), MediaSourceStreamOptions::default());
    let format = match get_probe().probe(
        &hint,
        stream,
        FormatOptions::default(),
        MetadataOptions::default(),
    ) {
        Ok(format) => format,
        // A demuxer that gives up on an encrypted track must not hide why.
        Err(err) => return Err(drm_before(path, probe_error(path, err))),
    };
    let container = container_of(&*format);
    let edits = bmff::Edits::read(path, container);
    let audio = collect_audio_tracks(&*format, &edits);
    Ok(Opened {
        format,
        audio,
        edits,
    })
}

/// What a track's edit list says to do before its first presented sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Lead {
    /// Source frames of silence before the track's first sample.
    silence: u64,
    /// Decoded source frames to discard first: the encoder's priming.
    skip: u64,
    /// At most this many source frames after the skip, when the container
    /// states how long the track is.
    cap: Option<u64>,
}

impl Lead {
    /// Converts an edit into frame counts at `rate`. No edit is nothing to do.
    fn from_edit(edit: Option<LeadEdit>, rate: u32) -> Self {
        edit.map_or(
            Self {
                silence: 0,
                skip: 0,
                cap: None,
            },
            |edit| Self {
                silence: ticks_to_frames(edit.lead_in.0, edit.lead_in.1, rate),
                skip: ticks_to_frames(edit.skip.0, edit.skip.1, rate),
                cap: edit
                    .cap
                    .map(|(ticks, timescale)| ticks_to_frames(ticks, timescale, rate)),
            },
        )
    }
}

/// The pure-Rust path. Never spawns a process.
fn extract_pure_rust(
    media_path: &Path,
    out_path: &Path,
    options: &ExtractOptions,
) -> Result<DecodedPcm> {
    let path = || media_path.to_path_buf();
    let mut opened = open(media_path)?;
    let requested = options.audio_track.unwrap_or(0);
    if opened.audio.is_empty() {
        return Err(Error::NoAudioTrack { path: path() });
    }
    let Some(selected) = opened.audio.get(requested) else {
        return Err(Error::AudioTrackNotFound {
            path: path(),
            requested,
            available: opened.audio.len(),
        });
    };
    if selected.encrypted {
        return Err(Error::EncryptedMedia { path: path() });
    }
    if !selected.supported {
        return Err(Error::UnsupportedCodec {
            path: path(),
            codec: selected.codec.clone(),
        });
    }

    // Use timeline packer across all containers (including ISO-BMFF) after
    // applying any edit-list head offset so dropped/corrupt packets are
    // silence-filled rather than shifting subsequent audio earlier.
    let _container = container_of(&*opened.format);
    let trust_timestamps = true;

    let params = track_audio_params(&*opened.format, selected.track_id, media_path)?;
    let source_rate = params.sample_rate.unwrap_or(TARGET_RATE);
    let source_channels = params
        .channels
        .as_ref()
        .map_or(1, |channels| channels.count());
    let time_base = find_track(&*opened.format, selected.track_id, media_path)?.time_base;
    let lead = Lead::from_edit(opened.edits.lead_edit(selected.track_id), source_rate);
    let max_silence_frames = u64::from(source_rate.max(1)).saturating_mul(86_400);
    if lead.silence > max_silence_frames {
        return Err(decode_failed(
            media_path,
            format!(
                "edit list lead-in ({} frames) exceeds 24h safety cap",
                lead.silence
            ),
        ));
    }

    let mut decoder = registry()
        .make_audio_decoder(&params, &AudioDecoderOptions::default())
        .map_err(|_| Error::UnsupportedCodec {
            path: path(),
            codec: selected.codec.clone(),
        })?;

    let mut resampler = Resampler::try_new(source_rate).map_err(|detail| Error::DecodeFailed {
        path: path(),
        detail,
    })?;
    let mut sink = PcmSink::create(out_path)?;
    let mut packer = TimelinePacker::new(source_rate);
    let mut interleaved: Vec<f32> = Vec::new();
    let mut mono: Vec<f32> = Vec::new();
    let mut resampled: Vec<f32> = Vec::new();
    let mut zeros = [0.0f32; 4096];
    // The edit list is applied once, at the head of the stream.
    let mut skip_left = lead.skip;
    let mut cap_left = lead.cap;
    let mut lead_in_emitted = lead.silence == 0;
    let mut decoded_any = false;
    let mut startup_failures = 0usize;
    let mut first_failure: Option<&'static str> = None;

    while let Some(packet) = next_packet(&mut *opened.format, media_path)? {
        // Never touch a video or subtitle packet: the demuxer reads the
        // container, the decoder below only sees this track's packets.
        if packet.track_id != selected.track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(buf) => buf,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(SymphoniaError::DecodeError(reason)) => {
                // A damaged packet is skipped; the timeline fills its hole
                // with silence. A track that never starts is a failure.
                if !decoded_any {
                    startup_failures += 1;
                    first_failure = first_failure.or(Some(reason));
                    if startup_failures >= STARTUP_FAILURE_LIMIT {
                        return Err(decode_failed(
                            media_path,
                            format!(
                                "the first {startup_failures} packets of the {} track were \
                                 damaged ({reason})",
                                selected.codec,
                            ),
                        ));
                    }
                }
                continue;
            }
            Err(err) => return Err(decode_failed(media_path, err.to_string())),
        };
        decoded_any = true;
        decoded.copy_to_vec_interleaved::<f32>(&mut interleaved);

        // Where the packet belongs, and how much of it is new.
        let channels = source_channels.max(1);
        let frames = u64::try_from(interleaved.len() / channels).unwrap_or(u64::MAX);
        let start = start_frames(time_base, &packet, source_rate);
        let placement = if trust_timestamps {
            packer.place(start, frames)
        } else {
            Placement::AS_IS
        };
        let mut drop_from_start = placement.trim;
        if skip_left > 0 {
            let skipped = skip_left.min(frames.saturating_sub(drop_from_start));
            drop_from_start += skipped;
            skip_left -= skipped;
        }
        let emit = match cap_left {
            Some(left) => {
                let emit = left.min(frames.saturating_sub(drop_from_start));
                cap_left = Some(left - emit);
                emit
            }
            None => frames.saturating_sub(drop_from_start),
        };
        if emit == 0 && placement.silence == 0 {
            continue;
        }
        if !lead_in_emitted {
            write_silence(
                lead.silence,
                &mut resampler,
                &mut sink,
                &mut zeros,
                &mut resampled,
            )?;
            lead_in_emitted = true;
        }
        if placement.silence > max_silence_frames {
            return Err(decode_failed(
                media_path,
                format!(
                    "timeline gap ({} frames) exceeds 24h safety cap",
                    placement.silence
                ),
            ));
        }
        write_silence(
            placement.silence,
            &mut resampler,
            &mut sink,
            &mut zeros,
            &mut resampled,
        )?;
        let from = usize::try_from(drop_from_start * channels as u64).unwrap_or(usize::MAX);
        let to = usize::try_from((drop_from_start + emit) * channels as u64).unwrap_or(usize::MAX);
        downmix_into(
            &interleaved[from.min(interleaved.len())..to.min(interleaved.len())],
            channels,
            &mut mono,
        );
        resampler.process(&mono, &mut resampled);
        sink.write(&resampled)?;
        if cap_left == Some(0) {
            // The edit list has been presented in full.
            break;
        }
    }

    if !decoded_any {
        return Err(no_samples(
            media_path,
            match (startup_failures, first_failure) {
                (0, _) | (_, None) => String::from("the audio track produced no samples"),
                (failures, Some(reason)) => format!(
                    "the audio track produced no samples; {failures} packets failed to \
                     decode ({reason})"
                ),
            },
        ));
    }
    resampler.flush(&mut resampled);
    sink.write(&resampled)?;
    if sink.samples() == 0 {
        return Err(no_samples(
            media_path,
            "the audio track's edit list leaves no audio".to_owned(),
        ));
    }
    let samples = sink.finish()?;

    Ok(DecodedPcm {
        path: out_path.to_path_buf(),
        samples,
        sample_rate: TARGET_RATE,
        codec: selected.codec.clone(),
        source_rate,
        source_channels,
        audio_track: requested,
        used_ffmpeg: false,
    })
}

fn split_stereo_channels(
    samples: &[f32],
    channels: usize,
    left: &mut Vec<f32>,
    right: &mut Vec<f32>,
) {
    left.clear();
    right.clear();
    match channels {
        0 => {}
        1 => {
            left.extend_from_slice(samples);
            right.extend_from_slice(samples);
        }
        2 => {
            for &[l, r] in samples.as_chunks::<2>().0 {
                left.push(l);
                right.push(r);
            }
        }
        n => {
            for frame in samples.chunks_exact(n) {
                // Fold multi-channel surround to balanced stereo (L/R + center/surround energy).
                let l = frame[0];
                let r = frame[1];
                let extra: f32 = frame[2..].iter().sum::<f32>() / ((n - 2) as f32).max(1.0);
                left.push(0.707 * l + 0.5 * extra);
                right.push(0.707 * r + 0.5 * extra);
            }
        }
    }
}

fn interleave_stereo(left: &[f32], right: &[f32], out: &mut Vec<f32>) {
    out.clear();
    for (&l, &r) in left.iter().zip(right.iter()) {
        out.push(l);
        out.push(r);
    }
}

#[allow(clippy::too_many_arguments)]
fn write_dual_silence(
    frames: u64,
    r16: &mut Resampler,
    r48_l: &mut Resampler,
    r48_r: &mut Resampler,
    sink_16: &mut PcmSink,
    sink_48: &mut PcmSink,
    zeros: &mut [f32; 4096],
    buf16: &mut Vec<f32>,
    buf48_l: &mut Vec<f32>,
    buf48_r: &mut Vec<f32>,
    buf48_interleaved: &mut Vec<f32>,
) -> Result<()> {
    let mut left = frames;
    while left > 0 {
        let take = left.min(zeros.len() as u64) as usize;
        let slice = &zeros[..take];
        r16.process(slice, buf16);
        sink_16.write(buf16)?;
        r48_l.process(slice, buf48_l);
        r48_r.process(slice, buf48_r);
        interleave_stereo(buf48_l, buf48_r, buf48_interleaved);
        sink_48.write(buf48_interleaved)?;
        left -= take as u64;
    }
    Ok(())
}

fn extract_dual_tap_pure_rust(
    media_path: &Path,
    mono_out_path: &Path,
    stereo_out_path: &Path,
    options: &ExtractOptions,
) -> Result<DualTapPcm> {
    let path = || media_path.to_path_buf();
    let mut opened = open(media_path)?;
    let requested = options.audio_track.unwrap_or(0);
    if opened.audio.is_empty() {
        return Err(Error::NoAudioTrack { path: path() });
    }
    let Some(selected) = opened.audio.get(requested) else {
        return Err(Error::AudioTrackNotFound {
            path: path(),
            requested,
            available: opened.audio.len(),
        });
    };
    if selected.encrypted {
        return Err(Error::EncryptedMedia { path: path() });
    }
    if !selected.supported {
        return Err(Error::UnsupportedCodec {
            path: path(),
            codec: selected.codec.clone(),
        });
    }

    let _container = container_of(&*opened.format);
    let trust_timestamps = true;

    let params = track_audio_params(&*opened.format, selected.track_id, media_path)?;
    let source_rate = params.sample_rate.unwrap_or(TARGET_RATE);
    let source_channels = params
        .channels
        .as_ref()
        .map_or(1, |channels| channels.count());
    let time_base = find_track(&*opened.format, selected.track_id, media_path)?.time_base;
    let lead = Lead::from_edit(opened.edits.lead_edit(selected.track_id), source_rate);
    let max_silence_frames = u64::from(source_rate.max(1)).saturating_mul(86_400);
    if lead.silence > max_silence_frames {
        return Err(decode_failed(
            media_path,
            format!(
                "edit list lead-in ({} frames) exceeds 24h safety cap",
                lead.silence
            ),
        ));
    }
    let track0_effective_start_ns = if source_rate > 0 {
        i64::try_from((lead.silence as i128 * 1_000_000_000) / i128::from(source_rate))
            .unwrap_or(i64::MAX)
    } else {
        0
    };

    let mut decoder = registry()
        .make_audio_decoder(&params, &AudioDecoderOptions::default())
        .map_err(|_| Error::UnsupportedCodec {
            path: path(),
            codec: selected.codec.clone(),
        })?;

    let mut resampler_16k =
        Resampler::try_new_with_target(source_rate, TARGET_RATE).map_err(|detail| {
            Error::DecodeFailed {
                path: path(),
                detail,
            }
        })?;
    let mut resampler_48k_l = Resampler::try_new_with_target(source_rate, DUB_TARGET_RATE)
        .map_err(|detail| Error::DecodeFailed {
            path: path(),
            detail,
        })?;
    let mut resampler_48k_r = Resampler::try_new_with_target(source_rate, DUB_TARGET_RATE)
        .map_err(|detail| Error::DecodeFailed {
            path: path(),
            detail,
        })?;

    let mut sink_16k = PcmSink::create(mono_out_path)?;
    let mut sink_48k = PcmSink::create(stereo_out_path)?;
    let mut packer = TimelinePacker::new(source_rate);

    let mut interleaved: Vec<f32> = Vec::new();
    let mut mono: Vec<f32> = Vec::new();
    let mut left_ch: Vec<f32> = Vec::new();
    let mut right_ch: Vec<f32> = Vec::new();
    let mut resampled_16: Vec<f32> = Vec::new();
    let mut resampled_48_l: Vec<f32> = Vec::new();
    let mut resampled_48_r: Vec<f32> = Vec::new();
    let mut resampled_48_interleaved: Vec<f32> = Vec::new();
    let mut zeros = [0.0f32; 4096];

    let mut skip_left = lead.skip;
    let mut cap_left = lead.cap;
    let mut lead_in_emitted = lead.silence == 0;
    let mut decoded_any = false;
    let mut startup_failures = 0usize;
    let mut first_failure: Option<&'static str> = None;

    while let Some(packet) = next_packet(&mut *opened.format, media_path)? {
        if packet.track_id != selected.track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(buf) => buf,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(SymphoniaError::DecodeError(reason)) => {
                if !decoded_any {
                    startup_failures += 1;
                    first_failure = first_failure.or(Some(reason));
                    if startup_failures >= STARTUP_FAILURE_LIMIT {
                        return Err(decode_failed(
                            media_path,
                            format!(
                                "the first {startup_failures} packets of the {} track were \
                                 damaged ({reason})",
                                selected.codec,
                            ),
                        ));
                    }
                }
                continue;
            }
            Err(err) => return Err(decode_failed(media_path, err.to_string())),
        };
        decoded_any = true;
        decoded.copy_to_vec_interleaved::<f32>(&mut interleaved);

        let channels = source_channels.max(1);
        let frames = u64::try_from(interleaved.len() / channels).unwrap_or(u64::MAX);
        let start = start_frames(time_base, &packet, source_rate);
        let placement = if trust_timestamps {
            packer.place(start, frames)
        } else {
            Placement::AS_IS
        };
        let mut drop_from_start = placement.trim;
        if skip_left > 0 {
            let skipped = skip_left.min(frames.saturating_sub(drop_from_start));
            drop_from_start += skipped;
            skip_left -= skipped;
        }
        let emit = match cap_left {
            Some(left) => {
                let emit = left.min(frames.saturating_sub(drop_from_start));
                cap_left = Some(left - emit);
                emit
            }
            None => frames.saturating_sub(drop_from_start),
        };
        if emit == 0 && placement.silence == 0 {
            continue;
        }
        if !lead_in_emitted {
            write_dual_silence(
                lead.silence,
                &mut resampler_16k,
                &mut resampler_48k_l,
                &mut resampler_48k_r,
                &mut sink_16k,
                &mut sink_48k,
                &mut zeros,
                &mut resampled_16,
                &mut resampled_48_l,
                &mut resampled_48_r,
                &mut resampled_48_interleaved,
            )?;
            lead_in_emitted = true;
        }
        if placement.silence > max_silence_frames {
            return Err(decode_failed(
                media_path,
                format!(
                    "timeline gap ({} frames) exceeds 24h safety cap",
                    placement.silence
                ),
            ));
        }
        write_dual_silence(
            placement.silence,
            &mut resampler_16k,
            &mut resampler_48k_l,
            &mut resampler_48k_r,
            &mut sink_16k,
            &mut sink_48k,
            &mut zeros,
            &mut resampled_16,
            &mut resampled_48_l,
            &mut resampled_48_r,
            &mut resampled_48_interleaved,
        )?;
        let from = usize::try_from(drop_from_start * channels as u64).unwrap_or(usize::MAX);
        let to = usize::try_from((drop_from_start + emit) * channels as u64).unwrap_or(usize::MAX);
        let window = &interleaved[from.min(interleaved.len())..to.min(interleaved.len())];

        downmix_into(window, channels, &mut mono);
        resampler_16k.process(&mono, &mut resampled_16);
        sink_16k.write(&resampled_16)?;

        split_stereo_channels(window, channels, &mut left_ch, &mut right_ch);
        resampler_48k_l.process(&left_ch, &mut resampled_48_l);
        resampler_48k_r.process(&right_ch, &mut resampled_48_r);
        interleave_stereo(
            &resampled_48_l,
            &resampled_48_r,
            &mut resampled_48_interleaved,
        );
        sink_48k.write(&resampled_48_interleaved)?;

        if cap_left == Some(0) {
            break;
        }
    }

    if !decoded_any {
        return Err(no_samples(
            media_path,
            match (startup_failures, first_failure) {
                (0, _) | (_, None) => String::from("the audio track produced no samples"),
                (failures, Some(reason)) => format!(
                    "the audio track produced no samples; {failures} packets failed to \
                     decode ({reason})"
                ),
            },
        ));
    }

    resampler_16k.flush(&mut resampled_16);
    sink_16k.write(&resampled_16)?;
    resampler_48k_l.flush(&mut resampled_48_l);
    resampler_48k_r.flush(&mut resampled_48_r);
    interleave_stereo(
        &resampled_48_l,
        &resampled_48_r,
        &mut resampled_48_interleaved,
    );
    sink_48k.write(&resampled_48_interleaved)?;

    if sink_16k.samples() == 0 {
        return Err(no_samples(
            media_path,
            "the audio track's edit list leaves no audio".to_owned(),
        ));
    }

    let samples_16k = sink_16k.finish()?;
    let samples_48k = sink_48k.finish()?;
    let video_duration_ns =
        (u128::from(samples_16k) * 1_000_000_000 / u128::from(TARGET_RATE)) as u64;

    Ok(DualTapPcm {
        mono_16k: DecodedPcm {
            path: mono_out_path.to_path_buf(),
            samples: samples_16k,
            sample_rate: TARGET_RATE,
            codec: selected.codec.clone(),
            source_rate,
            source_channels,
            audio_track: requested,
            used_ffmpeg: false,
        },
        stereo_48k: DecodedPcm {
            path: stereo_out_path.to_path_buf(),
            samples: samples_48k,
            sample_rate: DUB_TARGET_RATE,
            codec: selected.codec.clone(),
            source_rate,
            source_channels,
            audio_track: requested,
            used_ffmpeg: false,
        },
        track0_effective_start_ns,
        video_duration_ns,
    })
}

/// A sequential `f32le` writer that never holds the whole stream in memory.
///
/// Samples go to a `.part` file beside the target. The target appears, in
/// one piece, only when [`finish`](PcmSink::finish) succeeds; a failed or
/// killed extraction leaves nothing a resumed job could mistake for audio.
pub struct PcmSink {
    file: Option<File>,
    /// The complete stream.
    path: PathBuf,
    /// Where the samples land until they are complete.
    partial: PathBuf,
    samples: u64,
    /// Samples waiting to be written in one call.
    bytes: Vec<u8>,
}

/// Samples are written to the file in batches of at least this many bytes.
const WRITE_BATCH: usize = 64 * 1024;

impl PcmSink {
    /// Starts an empty `f32le` stream at `path`.
    pub fn create(path: &Path) -> Result<Self> {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(Path::to_path_buf);
        if let Some(parent) = &parent {
            std::fs::create_dir_all(parent).map_err(|source| {
                Error::file_io("cannot create the job directory", parent, source)
            })?;
        }
        let name = path.file_name().ok_or_else(|| {
            Error::file_io(
                "cannot create the PCM cache",
                path,
                io::Error::new(io::ErrorKind::InvalidInput, "not a file path"),
            )
        })?;
        static PART_NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let nonce = PART_NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut partial_name = name.to_os_string();
        partial_name.push(format!(".{}.{}.part", std::process::id(), nonce));
        let partial = match &parent {
            Some(parent) => parent.join(partial_name),
            None => PathBuf::from(partial_name),
        };
        let file = File::create(&partial)
            .map_err(|source| Error::file_io("cannot create the PCM cache", &partial, source))?;
        Ok(Self {
            file: Some(file),
            path: path.to_path_buf(),
            partial,
            samples: 0,
            bytes: Vec::new(),
        })
    }

    /// The path the completed stream is published to.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Samples written so far.
    pub fn samples(&self) -> u64 {
        self.samples
    }

    /// Appends `samples` as little-endian `f32`.
    pub fn write(&mut self, samples: &[f32]) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        self.bytes.reserve(samples.len() * 4);
        for sample in samples {
            self.bytes.extend_from_slice(&sample.to_le_bytes());
        }
        self.samples += samples.len() as u64;
        if self.bytes.len() >= WRITE_BATCH {
            self.write_batch()?;
        }
        Ok(())
    }

    /// Writes the pending samples out.
    fn write_batch(&mut self) -> Result<()> {
        if let Some(file) = self.file.as_mut() {
            file.write_all(&self.bytes).map_err(|source| {
                Error::file_io("cannot write the PCM cache", &self.partial, source)
            })?;
        }
        self.bytes.clear();
        Ok(())
    }

    /// Writes everything out, syncs it, and publishes the stream to its final
    /// path. Returns the number of samples written.
    pub fn finish(mut self) -> Result<u64> {
        self.write_batch()?;
        if let Some(file) = self.file.take() {
            file.sync_all().map_err(|source| {
                Error::file_io("cannot sync the PCM cache", &self.partial, source)
            })?;
            // Close the handle before renaming so Windows does not reject it.
        }
        std::fs::rename(&self.partial, &self.path)
            .map_err(|source| Error::file_io("cannot publish the PCM cache", &self.path, source))?;
        // Make the new directory entry durable along with its contents.
        if let Some(parent) = self
            .path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            && let Ok(directory) = File::open(parent)
        {
            let _ = directory.sync_all();
        }
        Ok(self.samples)
    }
}

impl Drop for PcmSink {
    fn drop(&mut self) {
        // Close the handle before removing the partial file (required on Windows).
        self.file.take();
        let _ = std::fs::remove_file(&self.partial);
    }
}

/// Runs `frames` of digital silence through the resampler into the sink.
fn write_silence(
    frames: u64,
    resampler: &mut Resampler,
    sink: &mut PcmSink,
    zeros: &mut [f32],
    resampled: &mut Vec<f32>,
) -> Result<()> {
    let mut left = frames;
    while left > 0 {
        let take = usize::try_from(left.min(zeros.len() as u64)).unwrap_or(zeros.len());
        resampler.process(&zeros[..take], resampled);
        sink.write(resampled)?;
        left -= take as u64;
    }
    Ok(())
}

/// Where a packet begins on the timeline, in source frames from time zero.
///
/// What the decoder already trimmed is added back, so a stream starts exactly
/// where its first presented sample is.
fn start_frames(time_base: Option<TimeBase>, packet: &Packet, rate: u32) -> Option<i64> {
    let ticks = packet
        .pts
        .get()
        .saturating_add(i64::try_from(packet.trim_start.get()).unwrap_or(i64::MAX));
    let seconds = time_base?.calc_time(Timestamp::new(ticks))?.as_secs_f64();
    Some((seconds * f64::from(rate)).round() as i64)
}

/// Averages every frame of interleaved `f32` into `mono`.
fn downmix_into(interleaved: &[f32], channels: usize, mono: &mut Vec<f32>) {
    mono.clear();
    let channels = channels.max(1);
    match channels {
        1 => mono.extend_from_slice(interleaved),
        2 => {
            for frame in interleaved.as_chunks::<2>().0 {
                mono.push((frame[0] + frame[1]) * 0.5);
            }
        }
        n => {
            // Dialogue lives in L/R/C; a plain mean keeps it intelligible and
            // does not need a per-layout downmix table.
            let inv = 1.0 / n as f32;
            for frame in interleaved.chunks_exact(n) {
                mono.push(frame.iter().sum::<f32>() * inv);
            }
        }
    }
}

/// The next packet, or `None` at the end of the stream.
fn next_packet(format: &mut dyn FormatReader, path: &Path) -> Result<Option<Packet>> {
    match format.next_packet() {
        Ok(Some(packet)) => {
            if packet.data.len() > crate::demux::MAX_VIDEO_PACKET_SCRATCH {
                return Err(decode_failed(
                    path,
                    format!(
                        "packet size {} bytes exceeds 64 MiB scratch cap",
                        packet.data.len()
                    ),
                ));
            }
            Ok(Some(packet))
        }
        Ok(None) => Ok(None),
        // Symphonia's readers signal the end of the stream this way.
        Err(SymphoniaError::IoError(err)) if err.kind() == io::ErrorKind::UnexpectedEof => Ok(None),
        Err(SymphoniaError::IoError(err)) => {
            Err(Error::file_io("cannot read the media file", path, err))
        }
        Err(err) => Err(decode_failed(path, err.to_string())),
    }
}

/// The pure-Rust codec registry, including the third-party Opus decoder.
fn registry() -> &'static CodecRegistry {
    static REGISTRY: OnceLock<CodecRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut codecs = CodecRegistry::new();
        register_enabled_codecs(&mut codecs);
        // At the fallback tier, so a first-party Symphonia Opus decoder
        // would win should one appear.
        codecs.register_audio_decoder_at_tier::<OpusDecoder>(Tier::Fallback);
        codecs
    })
}

/// Every audio track of the file, in file order.
///
/// Symphonia lists the tracks whose codec it can name. An ISO-BMFF track
/// with a sample entry it does not know, such as DTS or one marked `enca`
/// for DRM, would then be invisible. Those are taken from the box headers
/// instead, so an audio-track index counts every audio track and a protected
/// track is reported rather than silently missing.
fn collect_audio_tracks(format: &dyn FormatReader, edits: &bmff::Edits) -> Vec<AudioTrackInfo> {
    let codecs = registry();
    let mut named: Vec<AudioTrackInfo> = Vec::new();
    for track in format.tracks() {
        let Some(audio) = track
            .codec_params
            .as_ref()
            .and_then(|params| params.audio())
        else {
            continue;
        };
        let encrypted = edits.is_encrypted(track.id);
        let supported = !encrypted
            && !is_known_unsupported(audio.codec)
            && codecs.get_audio_decoder(audio.codec).is_some();
        named.push(AudioTrackInfo {
            index: named.len(),
            track_id: track.id,
            codec: codec_name(audio.codec),
            sample_rate: audio.sample_rate,
            channels: audio.channels.as_ref().map(|channels| channels.count()),
            supported,
            encrypted,
        });
    }
    let Some(headers) = edits.audio_headers() else {
        return named;
    };
    let mut merged: Vec<AudioTrackInfo> = headers
        .filter_map(|header| {
            let id = header.id?;
            Some(
                named
                    .iter()
                    .find(|info| info.track_id == id)
                    .cloned()
                    .unwrap_or_else(|| AudioTrackInfo {
                        index: 0,
                        track_id: id,
                        codec: sample_entry_name(header.sample_entry),
                        sample_rate: None,
                        channels: None,
                        supported: false,
                        encrypted: header.is_encrypted_audio(),
                    }),
            )
        })
        .collect();
    for info in &named {
        if !merged.iter().any(|track| track.track_id == info.track_id) {
            merged.push(info.clone());
        }
    }
    for (index, track) in merged.iter_mut().enumerate() {
        track.index = index;
    }
    merged
}

/// A readable name for an ISO-BMFF audio sample entry Symphonia did not know.
fn sample_entry_name(entry: Option<[u8; 4]>) -> String {
    match entry.as_ref() {
        Some(b"enca") => "encrypted audio (DRM)".to_owned(),
        Some(b"dtsc" | b"dtsh" | b"dtsl") => "DTS".to_owned(),
        Some(b"ac-3") => "AC-3".to_owned(),
        Some(b"ec-3") => "E-AC-3".to_owned(),
        Some(b"mlpa") => "Dolby TrueHD".to_owned(),
        Some(b"lpcm" | b"ipcm" | b"fpcm") => "PCM".to_owned(),
        Some(other) => format!("codec {}", String::from_utf8_lossy(other)),
        None => "unknown audio codec".to_owned(),
    }
}

/// A DRM-protected track explains a file better than a demuxer error does.
fn drm_before(path: &Path, fallback: Error) -> Error {
    if bmff::Edits::read(path, bmff::Edits::ISO_BMFF).has_encrypted_audio() {
        Error::EncryptedMedia {
            path: path.to_path_buf(),
        }
    } else {
        fallback
    }
}

/// The demuxer's short name of the container a reader handles.
fn container_of(format: &dyn FormatReader) -> &'static str {
    format.format_info().short_name
}

/// Codecs the locked policy names as "not pure Rust" (`plan/03`, section 1).
fn is_known_unsupported(codec: AudioCodecId) -> bool {
    use well_known::*;
    matches!(
        codec,
        CODEC_ID_TRUEHD | CODEC_ID_DCA | CODEC_ID_AC3 | CODEC_ID_EAC3 | CODEC_ID_AC4
    )
}

/// Whether `codec` is one of the linear PCM IDs.
fn is_pcm_id(codec: AudioCodecId) -> bool {
    use well_known::*;
    matches!(
        codec,
        CODEC_ID_PCM_S8
            | CODEC_ID_PCM_S8_PLANAR
            | CODEC_ID_PCM_U8
            | CODEC_ID_PCM_U8_PLANAR
            | CODEC_ID_PCM_S16LE
            | CODEC_ID_PCM_S16LE_PLANAR
            | CODEC_ID_PCM_S16BE
            | CODEC_ID_PCM_S16BE_PLANAR
            | CODEC_ID_PCM_U16LE
            | CODEC_ID_PCM_U16LE_PLANAR
            | CODEC_ID_PCM_U16BE
            | CODEC_ID_PCM_U16BE_PLANAR
            | CODEC_ID_PCM_S24LE
            | CODEC_ID_PCM_S24LE_PLANAR
            | CODEC_ID_PCM_S24BE
            | CODEC_ID_PCM_S24BE_PLANAR
            | CODEC_ID_PCM_U24LE
            | CODEC_ID_PCM_U24LE_PLANAR
            | CODEC_ID_PCM_U24BE
            | CODEC_ID_PCM_U24BE_PLANAR
            | CODEC_ID_PCM_S32LE
            | CODEC_ID_PCM_S32LE_PLANAR
            | CODEC_ID_PCM_S32BE
            | CODEC_ID_PCM_S32BE_PLANAR
            | CODEC_ID_PCM_U32LE
            | CODEC_ID_PCM_U32LE_PLANAR
            | CODEC_ID_PCM_U32BE
            | CODEC_ID_PCM_U32BE_PLANAR
            | CODEC_ID_PCM_F32LE
            | CODEC_ID_PCM_F32LE_PLANAR
            | CODEC_ID_PCM_F32BE
            | CODEC_ID_PCM_F32BE_PLANAR
            | CODEC_ID_PCM_F64LE
            | CODEC_ID_PCM_F64LE_PLANAR
            | CODEC_ID_PCM_F64BE
            | CODEC_ID_PCM_F64BE_PLANAR
            | CODEC_ID_PCM_ALAW
            | CODEC_ID_PCM_MULAW
    )
}

/// Friendly codec name for errors and `MediaInfo`.
#[must_use]
pub fn codec_name(codec: AudioCodecId) -> String {
    use well_known::*;
    match codec {
        CODEC_ID_AAC => "AAC".to_owned(),
        CODEC_ID_MP1 | CODEC_ID_MP2 | CODEC_ID_MP3 => "MP3".to_owned(),
        CODEC_ID_OPUS => "Opus".to_owned(),
        CODEC_ID_VORBIS => "Vorbis".to_owned(),
        CODEC_ID_FLAC => "FLAC".to_owned(),
        CODEC_ID_ALAC => "ALAC".to_owned(),
        CODEC_ID_AC3 => "AC-3".to_owned(),
        CODEC_ID_EAC3 => "E-AC-3".to_owned(),
        CODEC_ID_DCA => "DTS".to_owned(),
        CODEC_ID_TRUEHD => "Dolby TrueHD".to_owned(),
        other if is_pcm_id(other) => "PCM".to_owned(),
        other => format!("codec {other}"),
    }
}

/// The audio codec parameters of the track with `track_id`.
fn track_audio_params(
    format: &dyn FormatReader,
    track_id: u32,
    path: &Path,
) -> Result<AudioCodecParameters> {
    find_track(format, track_id, path)?
        .codec_params
        .as_ref()
        .and_then(|params| params.audio())
        .cloned()
        .ok_or_else(|| Error::NoAudioTrack {
            path: path.to_path_buf(),
        })
}

/// Finds a track by its Symphonia id.
fn find_track<'a>(format: &'a dyn FormatReader, track_id: u32, path: &Path) -> Result<&'a Track> {
    format
        .tracks()
        .iter()
        .find(|track| track.id == track_id)
        .ok_or_else(|| Error::NoAudioTrack {
            path: path.to_path_buf(),
        })
}

/// Duration of a track in milliseconds, as its container declares it.
fn track_duration_ms(format: &dyn FormatReader, audio: &AudioTrackInfo) -> Option<u64> {
    let track = format
        .tracks()
        .iter()
        .find(|track| track.id == audio.track_id)?;
    let rate = u64::from(track.codec_params.as_ref()?.audio()?.sample_rate?);
    if rate == 0 {
        return None;
    }
    match (track.duration, track.time_base) {
        (Some(duration), Some(time_base)) => {
            let time = time_base.calc_duration(Duration::new(duration.get()))?;
            Some(u64::try_from(time.as_millis()).ok()?)
        }
        _ => track
            .num_frames
            .and_then(|frames| u64::try_from(u128::from(frames) * 1_000 / u128::from(rate)).ok()),
    }
}

/// A hard decode failure, with the hint that FFmpeg may still read the file.
fn decode_failed(path: &Path, detail: impl Into<String>) -> Error {
    Error::DecodeFailed {
        path: path.to_path_buf(),
        detail: format!("{}{FFMPEG_HINT}", detail.into()),
    }
}

/// A track that yielded nothing.
fn no_samples(path: &Path, detail: String) -> Error {
    Error::DecodeFailed {
        path: path.to_path_buf(),
        detail,
    }
}

/// Maps a probe failure onto the media error taxonomy.
fn probe_error(path: &Path, err: SymphoniaError) -> Error {
    match err {
        SymphoniaError::Unsupported(_) => Error::UnsupportedContainer {
            path: path.to_path_buf(),
        },
        other => Error::DecodeFailed {
            path: path.to_path_buf(),
            detail: format!("{other}{FFMPEG_HINT}"),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A uniquely named directory that is removed when dropped.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("qhs-decode-{tag}-{}-{id}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn read_f32(path: &Path) -> Vec<f32> {
        std::fs::read(path)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect()
    }

    #[test]
    fn default_options_pick_the_first_track_and_stay_pure_rust() {
        let options = ExtractOptions::default();
        assert_eq!(options.audio_track, None);
        assert!(!options.ffmpeg_fallback);
    }

    #[test]
    fn the_ffmpeg_fallback_is_offered_for_codecs_and_streams_but_not_for_wrong_requests() {
        let path = Path::new("/tmp/x");
        assert!(ffmpeg_might_help(&Error::UnsupportedCodec {
            path: path.into(),
            codec: "DTS".into()
        }));
        assert!(ffmpeg_might_help(&Error::UnsupportedContainer {
            path: path.into()
        }));
        assert!(ffmpeg_might_help(&Error::DecodeFailed {
            path: path.into(),
            detail: String::new()
        }));
        assert!(!ffmpeg_might_help(&Error::EncryptedMedia {
            path: path.into()
        }));
        assert!(!ffmpeg_might_help(&Error::NoAudioTrack {
            path: path.into()
        }));
        assert!(!ffmpeg_might_help(&Error::AudioTrackNotFound {
            path: path.into(),
            requested: 1,
            available: 1
        }));
    }

    #[test]
    fn known_proprietary_codecs_are_marked_unsupported() {
        use well_known::*;
        for codec in [
            CODEC_ID_TRUEHD,
            CODEC_ID_DCA,
            CODEC_ID_AC3,
            CODEC_ID_EAC3,
            CODEC_ID_AC4,
        ] {
            assert!(is_known_unsupported(codec), "{codec}");
        }
        for codec in [
            CODEC_ID_AAC,
            CODEC_ID_OPUS,
            CODEC_ID_FLAC,
            CODEC_ID_ALAC,
            CODEC_ID_VORBIS,
            CODEC_ID_MP3,
        ] {
            assert!(!is_known_unsupported(codec), "{codec}");
        }
    }

    #[test]
    fn codec_names_are_human_readable() {
        use well_known::*;
        assert_eq!(codec_name(CODEC_ID_AAC), "AAC");
        assert_eq!(codec_name(CODEC_ID_TRUEHD), "Dolby TrueHD");
        assert_eq!(codec_name(CODEC_ID_DCA), "DTS");
        assert_eq!(codec_name(CODEC_ID_PCM_S16LE), "PCM");
        assert_eq!(codec_name(CODEC_ID_PCM_F32LE), "PCM");
        assert!(codec_name(CODEC_ID_SPEEX).starts_with("codec "));
    }

    #[test]
    fn stereo_downmix_is_the_mean_of_the_two_channels() {
        let mut mono = Vec::new();
        downmix_into(&[0.4, 0.2, -0.2, 0.2, 0.8, -0.4], 2, &mut mono);
        assert_eq!(mono, vec![0.3, 0.0, 0.2]);
        downmix_into(&[0.4, -0.4], 2, &mut mono);
        assert_eq!(mono, vec![0.0], "the previous packet's samples are gone");
        downmix_into(&[0.25, 0.75], 1, &mut mono);
        assert_eq!(mono, vec![0.25, 0.75], "mono is a copy");
        downmix_into(&[1.0, 1.0, 1.0, 1.0, 0.0, 0.0], 6, &mut mono);
        assert!((mono[0] - 4.0 / 6.0).abs() < 1e-6);
    }

    #[test]
    fn a_packet_start_adds_back_what_the_decoder_trimmed() {
        use std::num::NonZeroU32;
        use symphonia::core::units::Duration as SymDuration;
        let time_base = TimeBase::new(NonZeroU32::MIN, NonZeroU32::new(48_000).unwrap());
        let mut packet = Packet::new(0, Timestamp::new(-1105), SymDuration::new(1152), [0u8; 4]);
        assert_eq!(start_frames(Some(time_base), &packet, 48_000), Some(-1105));
        packet.trim_start = SymDuration::new(1105);
        assert_eq!(start_frames(Some(time_base), &packet, 48_000), Some(0));
        assert_eq!(start_frames(None, &packet, 48_000), None);
        // A 44.1 kHz track in a 1 ms Matroska clock: 1979 ms is 87 273.9
        // frames, which rounds to 87 274.
        let milli = TimeBase::new(NonZeroU32::MIN, NonZeroU32::new(1000).unwrap());
        let packet = Packet::new(0, Timestamp::new(1979), SymDuration::new(0), []);
        assert_eq!(start_frames(Some(milli), &packet, 44_100), Some(87_274));
    }

    #[test]
    fn a_sink_publishes_its_file_only_when_finished() {
        let dir = TempDir::new("sink-publish");
        let path = dir.0.join("audio.f32");
        let mut sink = PcmSink::create(&path).unwrap();
        let partial = sink.partial.clone();
        assert!(!path.exists(), "nothing is published yet");
        assert!(partial.exists(), "samples go to the partial file");
        sink.write(&[0.25, -0.5]).unwrap();
        assert_eq!(sink.samples(), 2);
        assert_eq!(sink.finish().unwrap(), 2);
        assert_eq!(read_f32(&path), vec![0.25, -0.5]);
        assert!(!partial.exists(), "the partial file is gone");
    }

    #[test]
    fn a_sink_that_never_finishes_leaves_nothing_behind() {
        let dir = TempDir::new("sink-abandon");
        let path = dir.0.join("audio.f32");
        let partial = {
            let mut sink = PcmSink::create(&path).unwrap();
            let partial = sink.partial.clone();
            sink.write(&[0.5; 1_000]).unwrap();
            partial
        };
        assert!(!path.exists());
        assert!(!partial.exists());
    }

    #[test]
    fn a_sink_replaces_a_previous_file_only_on_success() {
        let dir = TempDir::new("sink-replace");
        let path = dir.0.join("audio.f32");
        std::fs::write(&path, b"old").unwrap();
        {
            let mut sink = PcmSink::create(&path).unwrap();
            sink.write(&[1.0]).unwrap();
            assert_eq!(
                std::fs::read(&path).unwrap(),
                b"old",
                "the old file is untouched until the new one is complete"
            );
        }
        assert_eq!(
            std::fs::read(&path).unwrap(),
            b"old",
            "an abandoned sink does not destroy the previous file"
        );
        let mut sink = PcmSink::create(&path).unwrap();
        sink.write(&[0.0, 0.0, 0.0, 1.0]).unwrap();
        assert_eq!(sink.finish().unwrap(), 4);
        assert_eq!(read_f32(&path), vec![0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn a_sink_creates_missing_directories_and_rejects_a_path_without_a_file_name() {
        let dir = TempDir::new("sink-dirs");
        let nested = dir.0.join("a/b/jobs/key0/audio.f32");
        assert!(PcmSink::create(&nested).unwrap().finish().is_ok());
        assert!(nested.exists());
        let up = dir.0.join("a/b/jobs/key0/..");
        for not_a_file in [Path::new(""), Path::new("/"), up.as_path()] {
            assert!(
                PcmSink::create(not_a_file).is_err(),
                "`{}` has no file name",
                not_a_file.display()
            );
        }
    }

    #[test]
    fn a_sink_batches_small_writes_into_whole_files() {
        let dir = TempDir::new("sink-batch");
        let path = dir.0.join("audio.f32");
        let mut sink = PcmSink::create(&path).unwrap();
        let mut expected = Vec::new();
        // Far more than one batch, in writes too small to flush one.
        for i in 0..20_000u32 {
            let sample = i as f32 / 20_000.0;
            sink.write(&[sample, -sample]).unwrap();
            expected.extend_from_slice(&[sample, -sample]);
        }
        assert_eq!(
            sink.finish().unwrap(),
            u64::try_from(expected.len()).unwrap()
        );
        assert_eq!(read_f32(&path), expected);
    }

    #[test]
    fn a_decode_failure_points_at_the_fallback() {
        let err = decode_failed(Path::new("/tmp/x.mkv"), "unsupported feature: x");
        assert_eq!(
            err.to_string(),
            "failed to decode `/tmp/x.mkv`: unsupported feature: x; re-run with `--ffmpeg-fallback` \
             to decode it with an FFmpeg binary from `PATH`"
        );
    }

    #[test]
    fn unknown_sample_entries_get_readable_names() {
        assert_eq!(sample_entry_name(Some(*b"enca")), "encrypted audio (DRM)");
        assert_eq!(sample_entry_name(Some(*b"dtsc")), "DTS");
        assert_eq!(sample_entry_name(Some(*b"mlpa")), "Dolby TrueHD");
        assert_eq!(sample_entry_name(Some(*b"ac-3")), "AC-3");
        assert_eq!(sample_entry_name(Some(*b"sowt")), "codec sowt");
        // Bytes that are not text are replaced, one per invalid byte.
        let unreadable = format!("codec {}\0\u{1}", "\u{fffd}".repeat(2));
        assert_eq!(sample_entry_name(Some([0xff, 0xfe, 0, 1])), unreadable);
        assert_eq!(sample_entry_name(None), "unknown audio codec");
    }

    #[test]
    fn a_lead_edit_becomes_frame_counts() {
        assert_eq!(
            Lead::from_edit(None, 48_000),
            Lead {
                silence: 0,
                skip: 0,
                cap: None
            }
        );
        let edit = LeadEdit {
            lead_in: (1978, 1000),
            skip: (1024, 48_000),
            cap: Some((3022, 1000)),
        };
        assert_eq!(
            Lead::from_edit(Some(edit), 48_000),
            Lead {
                silence: 94_944,
                skip: 1024,
                cap: Some(145_056)
            }
        );
    }
}
