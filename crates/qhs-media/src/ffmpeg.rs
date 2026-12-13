//! Opt-in FFmpeg escape hatch for codecs the pure-Rust stack cannot decode
//! (`plan/00`, decision 10). This module is only called when the user passes
//! `--ffmpeg-fallback`; the engine itself never links FFmpeg, and never runs
//! it unless that flag is set.

use std::{
    io::Read,
    path::Path,
    process::{Command, Stdio},
};

use qhs_core::{Error, Result};

use crate::decode::{DecodedPcm, PcmSink};
use crate::resampler::TARGET_RATE;

/// The command the fallback looks up on `PATH`.
const FFMPEG: &str = "ffmpeg";

/// Extracts audio track `audio_track` of `media` to a `16 kHz` mono `f32le`
/// file with a user-installed `ffmpeg`.
///
/// The command is `ffmpeg -i <media> -map 0:a:<audio_track> -ac 1 -ar 16000
/// -f f32le -`. FFmpeg's `0:a:n` is the n-th audio stream of the file, which
/// is exactly this engine's audio track `n`, so `--audio-track` keeps its
/// meaning on the fallback path.
///
/// A missing or failing `ffmpeg` is reported as [`Error::FfmpegFallbackFailed`];
/// it is never a silent fallback.
pub fn extract(media: &Path, out_path: &Path, audio_track: usize) -> Result<DecodedPcm> {
    extract_with(FFMPEG, media, out_path, audio_track)
}

/// [`extract`](extract) with an explicit program name, so the "not installed"
/// path can be tested without touching the process environment.
pub(crate) fn extract_with(
    program: &str,
    media: &Path,
    out_path: &Path,
    audio_track: usize,
) -> Result<DecodedPcm> {
    let mut child = Command::new(program)
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(media)
        // Audio only, one chosen stream, never a video or subtitle stream.
        .arg("-map")
        .arg(format!("0:a:{audio_track}"))
        .args([
            "-vn", "-sn", "-dn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| Error::FfmpegFallbackFailed {
            detail: format!(
                "could not start `ffmpeg` from `PATH` ({err}); install FFmpeg or re-encode \
                 the track to AAC, Opus, MP3, FLAC, Vorbis or PCM"
            ),
        })?;

    let Some(mut stdout) = child.stdout.take() else {
        let _ = child.wait();
        return Err(Error::FfmpegFallbackFailed {
            detail: "ffmpeg did not provide a stdout pipe".to_owned(),
        });
    };
    // Drain stderr on its own thread so a chatty FFmpeg cannot block on a
    // full pipe while this thread is busy copying stdout.
    let stderr_thread = child.stderr.take().map(|pipe| {
        std::thread::spawn(move || {
            let mut captured = Vec::new();
            let _ = pipe.take(64 * 1024).read_to_end(&mut captured);
            captured
        })
    });

    let mut sink = match PcmSink::create(out_path) {
        Ok(sink) => sink,
        Err(err) => {
            let _ = child.kill();
            let _ = child.wait();
            if let Some(handle) = stderr_thread {
                let _ = handle.join();
            }
            return Err(err);
        }
    };
    let copied = copy_pcm(&mut stdout, &mut sink);
    if copied.is_err() {
        let _ = child.kill();
    }
    // Always reap the child, even if copying failed.
    let status = child.wait();
    let stderr_text = stderr_thread
        .and_then(|handle| handle.join().ok())
        .map(|bytes| String::from_utf8_lossy(&bytes).trim().to_owned())
        .unwrap_or_default();
    let written = copied?;
    let status = status.map_err(|err| Error::FfmpegFallbackFailed {
        detail: format!("waiting for ffmpeg failed: {err}"),
    })?;
    if !status.success() {
        return Err(Error::FfmpegFallbackFailed {
            detail: format!(
                "ffmpeg exited with {status}{}; the input may be encrypted, corrupt, or use \
                 a codec this FFmpeg build cannot decode",
                suffix(&stderr_text)
            ),
        });
    }
    if written == 0 {
        return Err(Error::FfmpegFallbackFailed {
            detail: format!("ffmpeg produced no audio samples{}", suffix(&stderr_text)),
        });
    }
    let samples = sink.finish()?;
    Ok(DecodedPcm {
        path: out_path.to_path_buf(),
        samples,
        sample_rate: TARGET_RATE,
        codec: FFMPEG.to_owned(),
        source_rate: TARGET_RATE,
        source_channels: 1,
        audio_track,
        used_ffmpeg: true,
    })
}

/// `": <text>"` for a non-empty detail, otherwise nothing.
fn suffix(stderr_text: &str) -> String {
    if stderr_text.is_empty() {
        String::new()
    } else {
        format!(": {stderr_text}")
    }
}

/// Copies `f32le` samples from `ffmpeg`'s stdout into `sink`; returns how
/// many were written. A partial float at the end of a read is carried over.
fn copy_pcm(stdout: &mut impl Read, sink: &mut PcmSink) -> Result<u64> {
    let mut buf = [0u8; 32 * 1024];
    let mut carry: Vec<u8> = Vec::with_capacity(3);
    let mut floats: Vec<f32> = Vec::with_capacity(buf.len() / 4);
    let mut written = 0u64;
    loop {
        let n = stdout
            .read(&mut buf)
            .map_err(|err| Error::FfmpegFallbackFailed {
                detail: format!("reading ffmpeg's output failed: {err}"),
            })?;
        if n == 0 {
            break;
        }
        carry.extend_from_slice(&buf[..n]);
        let usable = carry.len() - carry.len() % 4;
        floats.clear();
        floats.extend(
            carry[..usable]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk)),
        );
        sink.write(&floats)?;
        written += floats.len() as u64;
        carry.drain(..usable);
    }
    if !carry.is_empty() {
        return Err(Error::FfmpegFallbackFailed {
            detail: format!(
                "ffmpeg's output ended in the middle of a sample ({} trailing bytes)",
                carry.len()
            ),
        });
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A program name that cannot exist on any sane `PATH`.
    const MISSING: &str = "qhs-no-such-ffmpeg-7f3a";

    /// A uniquely named directory that is removed when dropped.
    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("qhs-{tag}-{}-{id}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// Whether a program can be started, so the tests that use a real one
    /// skip on a system that lacks it instead of failing.
    fn program_runs(program: &str) -> bool {
        Command::new(program)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok()
    }

    #[test]
    fn a_missing_ffmpeg_is_a_reported_fallback_failure() {
        let dir = TempDir::new("ffmpeg-missing");
        let media = dir.path.join("tone.mkv");
        let out = dir.path.join("out.f32");
        let err = extract_with(MISSING, &media, &out, 0).unwrap_err();
        assert!(
            matches!(&err, Error::FfmpegFallbackFailed { detail }
                if detail.starts_with("could not start `ffmpeg` from `PATH`")),
            "got {err}"
        );
        assert!(
            err.to_string()
                .contains("install FFmpeg or re-encode the track"),
            "{err}"
        );
        assert!(!out.exists());
    }

    #[test]
    fn a_program_that_exits_with_an_error_is_a_fallback_failure() {
        const FALSE: &str = "/bin/false";
        if !program_runs(FALSE) {
            // No such utility on this system; the error path is covered by
            // the missing-program test.
            return;
        }
        let dir = TempDir::new("ffmpeg-fails");
        let media = dir.path.join("tone.mkv");
        let out = dir.path.join("out.f32");
        // It starts, writes nothing, and exits non-zero.
        let err = extract_with(FALSE, &media, &out, 0).unwrap_err();
        assert!(
            matches!(&err, Error::FfmpegFallbackFailed { detail } if detail.contains("exited with")),
            "got {err}"
        );
        assert!(!out.exists(), "a failed fallback publishes nothing");
    }

    #[test]
    fn a_program_that_prints_no_audio_is_a_fallback_failure() {
        const TRUE: &str = "/bin/true";
        if !program_runs(TRUE) {
            return;
        }
        let dir = TempDir::new("ffmpeg-silent");
        let media = dir.path.join("tone.mkv");
        let out = dir.path.join("out.f32");
        // It starts, exits 0, and produces no samples.
        let err = extract_with(TRUE, &media, &out, 0).unwrap_err();
        assert!(
            matches!(&err, Error::FfmpegFallbackFailed { detail } if detail.contains("no audio samples")),
            "got {err}"
        );
        assert!(!out.exists());
    }

    #[test]
    #[cfg(unix)]
    fn a_program_that_prints_samples_produces_a_file_and_gets_the_track() {
        // A stand-in for ffmpeg: an executable script that records what it
        // was asked to do beside itself, writes two floats, and exits 0.
        if !program_runs("/bin/sh") {
            return;
        }
        let dir = TempDir::new("ffmpeg-sh");
        let script = dir.path.join("fake-ffmpeg.sh");
        let capture = dir.path.join("fake-ffmpeg.sh.args");
        std::fs::write(
            &script,
            concat!(
                "#!/bin/sh\n",
                "printf '%s\\n' \"$@\" > \"$0.args\"\n",
                // 1.0 then 0.0, little-endian.
                "printf '\\000\\000\\200\\077\\000\\000\\000\\000'\n",
            ),
        )
        .unwrap();
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let script = script.to_str().expect("the temporary directory is UTF-8");
        let media = dir.path.join("tone.mkv");
        let out = dir.path.join("out.f32");
        let pcm = extract_with(script, &media, &out, 3).unwrap();
        assert_eq!(pcm.samples, 2);
        assert_eq!(pcm.audio_track, 3);
        assert!(pcm.used_ffmpeg);
        assert_eq!(pcm.codec, "ffmpeg");
        let bytes = std::fs::read(&out).unwrap();
        assert_eq!(bytes.len(), 8);
        assert_eq!(f32::from_le_bytes(bytes[..4].try_into().unwrap()), 1.0);
        assert_eq!(f32::from_le_bytes(bytes[4..8].try_into().unwrap()), 0.0);

        let args = std::fs::read_to_string(&capture).unwrap();
        let media = media.to_str().unwrap();
        for expected in [
            format!("-i\n{media}\n"),
            "-map\n0:a:3\n".to_owned(),
            "-vn\n".to_owned(),
            "-ac\n1\n".to_owned(),
            "-ar\n16000\n".to_owned(),
            "-f\nf32le\n-\n".to_owned(),
        ] {
            assert!(
                args.contains(&expected),
                "ffmpeg was not asked for {expected:?}: {args:?}"
            );
        }
    }

    #[test]
    fn a_truncated_sample_stream_is_a_fallback_failure() {
        // One byte short of a whole float.
        let mut bytes: Vec<u8> = Vec::new();
        for sample in [0.25f32, -0.5] {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        bytes.push(0x7f);
        let dir = TempDir::new("ffmpeg-truncated");
        let mut sink = PcmSink::create(&dir.path.join("out.f32")).unwrap();
        let err = copy_pcm(&mut bytes.as_slice(), &mut sink).unwrap_err();
        assert!(
            matches!(&err, Error::FfmpegFallbackFailed { detail }
                if detail.contains("in the middle of a sample")),
            "got {err}"
        );
    }

    #[test]
    fn the_pcm_copy_spans_read_boundaries_whole() {
        let samples: Vec<f32> = (0..100_000).map(|i| i as f32 / 100_000.0).collect();
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let dir = TempDir::new("ffmpeg-copy");
        let mut sink = PcmSink::create(&dir.path.join("out.f32")).unwrap();
        let written = copy_pcm(&mut bytes.as_slice(), &mut sink).unwrap();
        assert_eq!(written, 100_000);
        assert_eq!(sink.finish().unwrap(), 100_000);
    }

    #[test]
    fn the_error_suffix_is_empty_without_a_detail() {
        assert_eq!(suffix(""), "");
        assert_eq!(suffix("boom"), ": boom");
    }
}
