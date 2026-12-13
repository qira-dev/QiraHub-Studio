//! BLAKE3 job keys that name the checkpoint directory of a job.

use std::{
    fmt,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
    str::FromStr,
    time::{SystemTime, UNIX_EPOCH},
};

use crate::{
    blake3::Hasher,
    contracts::AudioTrackMeta,
    error::{Error, Result},
    lang::{Iso639_1, NllbLangCode},
};

/// Descriptor for a discovered audio stream inside a media container.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioTrackInfo {
    /// Zero-based audio track index.
    pub index: usize,
    /// Decoded codec and speaker metadata.
    pub meta: AudioTrackMeta,
    /// Optional container language tag.
    pub lang: Option<Iso639_1>,
}

/// Optional external script or subtitle input for `0`-audio AI-generated videos.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum DubbingSourceMode {
    /// Standard pipeline: extract and transcribe audio from the media file.
    #[default]
    FromMediaAudio,
    /// Bypass VAD/ASR using an external script or subtitle file (for 0-audio videos).
    ExternalScript {
        /// Path to the external script/subtitle file.
        script_path: std::path::PathBuf,
    },
}

/// Extended v0.2.0 media job descriptor supporting 0-audio videos and external script dubbing.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExtendedJobConfig {
    /// Discovered audio tracks (`empty` for 0-audio AI-generated videos).
    pub audio_tracks: Vec<AudioTrackInfo>,
    /// Dubbing source mode.
    pub dubbing_mode: DubbingSourceMode,
}

/// Bytes hashed from the start, and again from the end, of the media file.
const WINDOW_BYTES: u64 = 64 * 1024;

/// Operation kind encoded in extended [`JobKey`] computation so different
/// operations on the same media never collide on WAL files.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum JobKind {
    /// Subtitle extraction / transcription / translation.
    #[default]
    Sub,
    /// AI dubbing + mixing + mastering.
    Dub,
    /// Lossless video passthrough remuxing.
    Remux,
    /// Pure-Rust native audio decoding.
    AudioDecode,
}

impl JobKind {
    /// Stable lowercase identifier hashed into [`JobKey`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sub => "sub",
            Self::Dub => "dub",
            Self::Remux => "remux",
            Self::AudioDecode => "audio_decode",
        }
    }
}

/// Optional dubbing/remux parameters hashed into [`JobKey::compute_extended`]
/// so changing parameters or editing a `0`-audio script invalidates stale WALs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExtendedJobKeyParams<'a> {
    /// Target integrated loudness in LUFS (e.g. `-16.0` or `-14.0`).
    pub target_lufs: Option<f32>,
    /// Target dubbing codec (e.g. `"opus"` or `"aac"`).
    pub dub_codec: Option<&'a str>,
    /// WSOLA speed bounds `(min, max)` (e.g. `(0.85, 1.25)`).
    pub wsola_bounds: Option<(f32, f32)>,
    /// External script or subtitle path for `0`-audio AI videos (canonicalized head+tail+size hashed).
    pub script_path: Option<&'a Path>,
    /// Selected audio tracks to keep during remux.
    pub keep_audio_tracks: Option<&'a [usize]>,
    /// Target container format (e.g. `"mp4"` or `"mkv"`).
    pub target_container: Option<&'a str>,
}

impl<'a> ExtendedJobKeyParams<'a> {
    fn is_empty(&self) -> bool {
        self.target_lufs.is_none()
            && self.dub_codec.is_none()
            && self.wsola_bounds.is_none()
            && self.script_path.is_none()
            && self.keep_audio_tracks.is_none()
            && self.target_container.is_none()
    }
}

/// Marks the hashed input as a job key of this input format, so that a later
/// format change never computes a key that collides with an older checkpoint.
const DOMAIN: &[u8] = b"qhs/job-key/v2";
const DOMAIN_EXTENDED: &[u8] = b"qhs/job-key/v3";

/// The media file and the settings that identify a job.
///
/// Two jobs that differ in any field get different keys, and therefore never
/// resume each other's checkpoint (`plan/04`, section 3).
#[derive(Clone, Copy, Debug)]
pub struct JobSpec<'a> {
    /// The video or audio file to transcribe.
    pub media_path: &'a Path,
    /// Zero-based audio track index (`None` normalizes to `0`).
    pub audio_track: Option<usize>,
    /// Identity of the models the job's cached results depend on, the ASR
    /// model and the translation model, including their quantization.
    pub model_id: &'a str,
    /// Language the ASR is locked to, when `--force-lang` is given.
    pub force_lang: Option<Iso639_1>,
    /// Languages to translate into, in any order.
    pub target_langs: &'a [NllbLangCode],
}

/// The checkpoint identity of a job, printed as 64 lowercase hexadecimal digits.
///
/// The key hashes the size, the first and last 64 KiB and the modification
/// time of the media file together with the model identity, the forced source
/// language and the target languages. It names the job directory,
/// `<cache>/qhs/jobs/<key>/`, so it is also the job id of the MCP server.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct JobKey([u8; 32]);

impl JobKey {
    /// Computes the key of a job from its media file and settings.
    pub fn compute(spec: &JobSpec<'_>) -> Result<Self> {
        Self::compute_extended(spec, JobKind::Sub, &ExtendedJobKeyParams::default())
    }

    /// Computes a [`JobKey`] isolated by [`JobKind`] and optional dubbing/remux parameters.
    ///
    /// When `kind == JobKind::Sub` and `extra` has all fields `None`, this produces the
    /// exact `qhs/job-key/v2` digest for backward compatibility with existing checkpoints.
    pub fn compute_extended(
        spec: &JobSpec<'_>,
        kind: JobKind,
        extra: &ExtendedJobKeyParams<'_>,
    ) -> Result<Self> {
        let open = |source: std::io::Error| {
            Error::file_io("cannot open the media file", spec.media_path, source)
        };
        let mut file = File::open(spec.media_path).map_err(open)?;
        let metadata = file.metadata().map_err(open)?;
        let modified = metadata.modified().map_err(|source| {
            Error::file_io(
                "cannot read the media file's timestamp",
                spec.media_path,
                source,
            )
        })?;

        let is_legacy_sub = kind == JobKind::Sub && extra.is_empty();
        let mut hasher = Hasher::new();
        hasher.update(if is_legacy_sub {
            DOMAIN
        } else {
            DOMAIN_EXTENDED
        });
        feed(&mut hasher, &metadata.len().to_le_bytes());
        hash_window(
            &mut file,
            metadata.len(),
            Window::Start,
            &mut hasher,
            spec.media_path,
        )?;
        hash_window(
            &mut file,
            metadata.len(),
            Window::End,
            &mut hasher,
            spec.media_path,
        )?;
        feed(&mut hasher, &unix_nanos(modified).to_le_bytes());
        let track = spec.audio_track.unwrap_or(0) as u64;
        feed(&mut hasher, &track.to_le_bytes());
        feed(&mut hasher, spec.model_id.as_bytes());
        match spec.force_lang {
            // A language code is never empty, so an empty field means "no forced language".
            Some(force_lang) => feed(&mut hasher, force_lang.as_str().as_bytes()),
            None => feed(&mut hasher, &[]),
        }
        // The target languages are hashed as a set: their order and duplicates
        // do not change the key, because they do not change what the job produces.
        let mut targets = spec.target_langs.to_vec();
        targets.sort_unstable();
        targets.dedup();
        feed(&mut hasher, &targets.len().to_le_bytes());
        for target in &targets {
            feed(&mut hasher, target.as_str().as_bytes());
        }

        if !is_legacy_sub {
            feed(&mut hasher, kind.as_str().as_bytes());
            match extra.target_lufs {
                Some(lufs) => feed(&mut hasher, &lufs.to_bits().to_le_bytes()),
                None => feed(&mut hasher, &[]),
            }
            match extra.dub_codec {
                Some(codec) => feed(&mut hasher, codec.as_bytes()),
                None => feed(&mut hasher, &[]),
            }
            match extra.wsola_bounds {
                Some((lo, hi)) => {
                    let mut buf = [0u8; 8];
                    buf[..4].copy_from_slice(&lo.to_bits().to_le_bytes());
                    buf[4..].copy_from_slice(&hi.to_bits().to_le_bytes());
                    feed(&mut hasher, &buf);
                }
                None => feed(&mut hasher, &[]),
            }
            match extra.script_path {
                Some(script_path) => {
                    let digest = hash_script_head_tail(script_path)?;
                    feed(&mut hasher, &digest);
                }
                None => feed(&mut hasher, &[]),
            }
            match extra.keep_audio_tracks {
                Some(tracks) => {
                    let mut sorted = tracks.to_vec();
                    sorted.sort_unstable();
                    sorted.dedup();
                    feed(&mut hasher, &sorted.len().to_le_bytes());
                    for t in sorted {
                        feed(&mut hasher, &(t as u64).to_le_bytes());
                    }
                }
                None => feed(&mut hasher, &[]),
            }
            match extra.target_container {
                Some(container) => feed(&mut hasher, container.as_bytes()),
                None => feed(&mut hasher, &[]),
            }
        }

        Ok(Self(hasher.finalize()))
    }

    /// The 32 digest bytes.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// The key as 64 lowercase hexadecimal digits, the form used as a directory name.
    pub fn to_hex(&self) -> String {
        let mut hex = String::with_capacity(64);
        for byte in self.0 {
            hex.push(HEX_DIGITS[(byte >> 4) as usize] as char);
            hex.push(HEX_DIGITS[(byte & 0x0f) as usize] as char);
        }
        hex
    }
}

impl fmt::Display for JobKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.to_hex())
    }
}

impl FromStr for JobKey {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self> {
        let invalid = || Error::InvalidJobKey {
            input: text.to_owned(),
        };
        let bytes = text.as_bytes();
        if bytes.len() != 64 {
            return Err(invalid());
        }
        let mut key = [0; 32];
        for (slot, pair) in key.iter_mut().zip(bytes.as_chunks::<2>().0) {
            *slot = (hex_digit(pair[0]).ok_or_else(invalid)? << 4)
                | hex_digit(pair[1]).ok_or_else(invalid)?;
        }
        Ok(Self(key))
    }
}

/// Hashes the canonicalized external script/subtitle head+tail+size+mtime for `0`-audio dubbing.
fn hash_script_head_tail(path: &Path) -> Result<[u8; 32]> {
    let canonical = std::fs::canonicalize(path)
        .map_err(|source| Error::file_io("cannot canonicalize script file", path, source))?;
    let mut file = File::open(&canonical)
        .map_err(|source| Error::file_io("cannot open script file", &canonical, source))?;
    let meta = file
        .metadata()
        .map_err(|source| Error::file_io("cannot stat script file", &canonical, source))?;
    let modified = meta
        .modified()
        .map_err(|source| Error::file_io("cannot read script mtime", &canonical, source))?;
    let mut hasher = Hasher::new();
    hasher.update(b"qhs/script-digest/v1");
    feed(&mut hasher, &meta.len().to_le_bytes());
    hash_window(
        &mut file,
        meta.len(),
        Window::Start,
        &mut hasher,
        &canonical,
    )?;
    hash_window(&mut file, meta.len(), Window::End, &mut hasher, &canonical)?;
    feed(&mut hasher, &unix_nanos(modified).to_le_bytes());
    Ok(hasher.finalize())
}

/// The end of the file a window is hashed from.
enum Window {
    Start,
    End,
}

const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

/// Hashes up to [`WINDOW_BYTES`] of the file from one end, prefixed by the number
/// of bytes that follow, so that a one-byte file never reads as a two-byte one.
fn hash_window(
    file: &mut File,
    len: u64,
    window: Window,
    hasher: &mut Hasher,
    path: &Path,
) -> Result<()> {
    let size = len.min(WINDOW_BYTES);
    let start = match window {
        Window::Start => 0,
        Window::End => len - size,
    };
    file.seek(SeekFrom::Start(start))
        .map_err(|source| Error::file_io("cannot seek in the media file", path, source))?;
    let mut buffer = [0; 16 * 1024];
    hasher.update(&size.to_le_bytes());
    let mut remaining = size;
    while remaining > 0 {
        let chunk = remaining.min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..chunk])
            .map_err(|source| Error::file_io("cannot read the media file", path, source))?;
        hasher.update(&buffer[..chunk]);
        remaining -= chunk as u64;
    }
    Ok(())
}

/// Hashes one field after its byte length, so that neighbouring fields cannot merge.
fn feed(hasher: &mut Hasher, field: &[u8]) {
    hasher.update(&(field.len() as u64).to_le_bytes());
    hasher.update(field);
}

/// The time as nanoseconds since the Unix epoch, signed.
fn unix_nanos(time: SystemTime) -> i128 {
    match time.duration_since(UNIX_EPOCH) {
        Ok(since) => (since.as_secs() as i128) * 1_000_000_000 + i128::from(since.subsec_nanos()),
        Err(before) => {
            -((before.duration().as_secs() as i128) * 1_000_000_000
                + i128::from(before.duration().subsec_nanos()))
        }
    }
}

fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::PathBuf,
        time::{Duration, UNIX_EPOCH},
    };

    use super::*;
    use crate::test_support::TempDir;

    fn write_file(dir: &TempDir, name: &str, bytes: &[u8]) -> PathBuf {
        let path = dir.path().join(name);
        fs::write(&path, bytes).unwrap();
        path
    }

    fn key(spec: &JobSpec<'_>) -> JobKey {
        JobKey::compute(spec).unwrap()
    }

    fn spec<'a>(media_path: &'a Path, target_langs: &'a [NllbLangCode]) -> JobSpec<'a> {
        JobSpec {
            media_path,
            audio_track: None,
            model_id: "whisper-large-v3-turbo",
            force_lang: None,
            target_langs,
        }
    }

    fn bengali() -> [NllbLangCode; 1] {
        [NllbLangCode::from_iso("bn").unwrap()]
    }

    #[test]
    fn the_same_job_always_gets_the_same_key() {
        let dir = TempDir::new("job-key-same");
        let media = write_file(&dir, "movie.mp4", b"same content");
        let targets = bengali();
        let first = key(&spec(&media, &targets));
        let second = key(&spec(&media, &targets));
        assert_eq!(first, second);
        assert_eq!(first.to_hex(), second.to_hex());
    }

    #[test]
    fn target_languages_are_hashed_as_a_set() {
        let dir = TempDir::new("job-key-set");
        let media = write_file(&dir, "movie.mp4", b"content");
        let [bengali, english] = [
            NllbLangCode::from_iso("bn").unwrap(),
            NllbLangCode::from_iso("en").unwrap(),
        ];
        assert_ne!(bengali, english);
        assert_eq!(
            key(&spec(&media, &[bengali, english])),
            key(&spec(&media, &[english, bengali])),
        );
        assert_eq!(
            key(&spec(&media, &[bengali, english, bengali])),
            key(&spec(&media, &[english, bengali])),
        );
        assert_ne!(
            key(&spec(&media, &[bengali])),
            key(&spec(&media, &[english]))
        );
        assert_ne!(key(&spec(&media, &[])), key(&spec(&media, &[bengali])));
    }

    #[test]
    fn every_setting_changes_the_key() {
        let dir = TempDir::new("job-key-settings");
        let media = write_file(&dir, "movie.mp4", b"content");
        let targets = bengali();
        let base = key(&spec(&media, &targets));

        let forced = JobSpec {
            force_lang: Some("bn".parse().unwrap()),
            ..spec(&media, &targets)
        };
        let other_model = JobSpec {
            model_id: "whisper-small",
            ..spec(&media, &targets)
        };
        let track_0 = JobSpec {
            audio_track: Some(0),
            ..spec(&media, &targets)
        };
        let track_1 = JobSpec {
            audio_track: Some(1),
            ..spec(&media, &targets)
        };
        assert_ne!(base, key(&forced));
        assert_ne!(base, key(&other_model));
        assert_eq!(base, key(&track_0));
        assert_ne!(base, key(&track_1));
    }

    #[test]
    fn a_change_to_the_head_or_tail_of_the_media_changes_the_key() {
        let dir = TempDir::new("job-key-windows");
        let media = write_file(&dir, "movie.mp4", b"head of the file");
        let targets = bengali();
        let base = key(&spec(&media, &targets));

        let mut head = fs::read(&media).unwrap();
        head[0] ^= 0xff;
        fs::write(&media, &head).unwrap();
        assert_ne!(base, key(&spec(&media, &targets)));

        fs::write(&media, b"head of the fil").unwrap();
        assert_ne!(
            base,
            key(&spec(&media, &targets)),
            "a shorter file is a different key"
        );
        fs::write(&media, b"head of the file").unwrap();

        fs::write(&media, b"head of the file!").unwrap();
        assert_ne!(base, key(&spec(&media, &targets)));
    }

    #[test]
    fn a_change_between_the_hashed_windows_is_left_to_the_modification_time() {
        let dir = TempDir::new("job-key-middle");
        let media = dir.path().join("movie.mp4");
        let mut bytes = vec![0; 300 * 1024];
        bytes[150 * 1024] = 1;
        fs::write(&media, &bytes).unwrap();
        set_mtime(&media, 1_700_000_000);
        let targets = bengali();
        let base = key(&spec(&media, &targets));

        // The edit is outside both 64 KiB windows; the file is restored to the
        // same size and the same modification time it had before.
        bytes[150 * 1024] = 2;
        fs::write(&media, &bytes).unwrap();
        set_mtime(&media, 1_700_000_000);
        assert_eq!(
            key(&spec(&media, &targets)),
            base,
            "size, windows and mtime are unchanged"
        );

        set_mtime(&media, 1_700_000_001);
        assert_ne!(key(&spec(&media, &targets)), base, "the mtime now differs");
    }

    #[test]
    fn short_and_empty_files_are_keyed_like_any_other() {
        let dir = TempDir::new("job-key-short");
        let empty = write_file(&dir, "empty.mp4", b"");
        let short = write_file(&dir, "short.mp4", b"tiny");
        assert_ne!(
            key(&spec(&empty, &bengali())),
            key(&spec(&short, &bengali()))
        );
        assert_ne!(key(&spec(&empty, &bengali())), key(&spec(&empty, &[])));
    }

    #[test]
    fn a_missing_media_file_is_an_error() {
        let dir = TempDir::new("job-key-missing");
        let error = JobKey::compute(&spec(&dir.path().join("gone.mp4"), &bengali())).unwrap_err();
        assert!(
            matches!(&error, Error::FileIo { path, .. } if path.file_name().unwrap() == "gone.mp4")
        );
        assert!(error.to_string().contains("cannot open the media file"));
    }

    #[test]
    fn keys_print_as_64_lowercase_hex_digits_and_parse_back() {
        let dir = TempDir::new("job-key-hex");
        let media = write_file(&dir, "movie.mp4", b"content");
        let job_key = key(&spec(&media, &bengali()));
        let hex = job_key.to_hex();
        assert_eq!(hex.len(), 64);
        assert_eq!(hex, hex.to_lowercase());
        assert!(hex.bytes().all(|byte| byte.is_ascii_hexdigit()));
        assert_eq!(hex.parse::<JobKey>().unwrap(), job_key);
        assert_eq!(
            "ABCDEF".parse::<JobKey>().unwrap_err().to_string(),
            "`ABCDEF` is not a job key; expected 64 hexadecimal digits"
        );
        assert!("z".repeat(64).parse::<JobKey>().is_err());
        assert!("00".repeat(32).parse::<JobKey>().is_ok());
        assert_eq!(
            "00".repeat(32).parse::<JobKey>().unwrap().as_bytes(),
            &[0; 32]
        );
    }

    #[test]
    fn the_key_of_a_known_fixture_is_stable_across_releases() {
        // Changing the hash input would silently abandon existing checkpoints;
        // this pin is the test for that.
        let dir = TempDir::new("job-key-fixture");
        let media = write_file(&dir, "movie.mp4", b"QiraHub_SUB job key fixture");
        set_mtime(&media, 1_700_000_000);
        let job_key = key(&spec(&media, &bengali()));
        assert_eq!(
            job_key.to_hex(),
            "46f34bf53c05e7e11c64ecc9368814273e6d04480eaedfec081dc610b0023d17"
        );
    }

    fn set_mtime(path: &Path, unix_seconds: u64) {
        let file = fs::OpenOptions::new().write(true).open(path).unwrap();
        file.set_modified(UNIX_EPOCH + Duration::from_secs(unix_seconds))
            .unwrap();
    }

    #[test]
    fn extended_job_key_isolates_job_kind_params_and_script_edits() {
        let dir = TempDir::new("job-key-extended");
        let media = write_file(&dir, "movie.mp4", b"same media bytes");
        let script = write_file(
            &dir,
            "script.srt",
            b"1\n00:00:00,000 --> 00:00:02,000\nHello\n",
        );
        let targets = bengali();
        let sp = spec(&media, &targets);

        let k_sub =
            JobKey::compute_extended(&sp, JobKind::Sub, &ExtendedJobKeyParams::default()).unwrap();
        let k_dub = JobKey::compute_extended(
            &sp,
            JobKind::Dub,
            &ExtendedJobKeyParams {
                target_lufs: Some(-16.0),
                dub_codec: Some("opus"),
                wsola_bounds: Some((0.85, 1.25)),
                script_path: Some(&script),
                ..Default::default()
            },
        )
        .unwrap();
        let k_remux = JobKey::compute_extended(
            &sp,
            JobKind::Remux,
            &ExtendedJobKeyParams {
                keep_audio_tracks: Some(&[0, 1]),
                target_container: Some("mkv"),
                ..Default::default()
            },
        )
        .unwrap();
        let k_dec =
            JobKey::compute_extended(&sp, JobKind::AudioDecode, &ExtendedJobKeyParams::default())
                .unwrap();

        assert_ne!(k_sub, k_dub);
        assert_ne!(k_sub, k_remux);
        assert_ne!(k_sub, k_dec);
        assert_ne!(k_dub, k_remux);
        assert_ne!(k_dub, k_dec);
        assert_ne!(k_remux, k_dec);

        // Changing target_lufs or editing the script produces a distinct JobKey.
        let k_dub_lufs14 = JobKey::compute_extended(
            &sp,
            JobKind::Dub,
            &ExtendedJobKeyParams {
                target_lufs: Some(-14.0),
                dub_codec: Some("opus"),
                wsola_bounds: Some((0.85, 1.25)),
                script_path: Some(&script),
                ..Default::default()
            },
        )
        .unwrap();
        assert_ne!(k_dub, k_dub_lufs14);

        fs::write(&script, b"1\n00:00:00,000 --> 00:00:02,000\nEdited!\n").unwrap();
        let k_dub_edited = JobKey::compute_extended(
            &sp,
            JobKind::Dub,
            &ExtendedJobKeyParams {
                target_lufs: Some(-16.0),
                dub_codec: Some("opus"),
                wsola_bounds: Some((0.85, 1.25)),
                script_path: Some(&script),
                ..Default::default()
            },
        )
        .unwrap();
        assert_ne!(k_dub, k_dub_edited);
    }
}
