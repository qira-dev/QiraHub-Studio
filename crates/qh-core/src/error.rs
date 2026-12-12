//! The error taxonomy every stage of the `qhsub` engine reports through.

use std::path::PathBuf;

use thiserror::Error;

/// Result alias used across the workspace.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Every failure the engine reports to the user, grouped by pipeline stage.
///
/// Each message says what went wrong and, wherever the user can act on it, what to do next.
#[derive(Debug, Error)]
pub enum Error {
    // ---- Generic failures
    /// An I/O failure that is not tied to a particular filesystem path.
    #[error(transparent)]
    Io(#[from] std::io::Error),

    /// An I/O failure on a filesystem path.
    #[error("{context} `{path}`: {source}")]
    FileIo {
        /// What the engine was doing, for example `cannot open the checkpoint`.
        context: &'static str,
        /// The path that could not be accessed.
        path: PathBuf,
        /// The underlying error.
        #[source]
        source: std::io::Error,
    },

    /// A JSON value could not be serialized.
    #[error(transparent)]
    Json(#[from] serde_json::Error),

    // ---- Language identifiers and engine settings
    /// A code is not an ISO 639-1 language.
    #[error("`{input}` is not a known ISO 639-1 language code")]
    UnknownIso6391 {
        /// The rejected code.
        input: String,
    },

    /// A code does not name a language the translation model supports.
    #[error(
        "`{input}` does not name an NLLB-200 language; use a tag such as `ben_Beng` \
         or an ISO 639-1/2/3 code such as `bn` or `ben`"
    )]
    UnknownNllbLangCode {
        /// The rejected code.
        input: String,
    },

    /// An ISO 639-3 code is shared by several languages of the translation model.
    #[error("`{input}` names several languages; use one of: {candidates}")]
    AmbiguousLanguageCode {
        /// The ambiguous code.
        input: String,
        /// The tags that share it, as a comma-separated list.
        candidates: String,
    },

    // ---- Media extraction (`qh-media`, `plan/03` section 1)
    /// The file is not one of the containers the pure-Rust demuxer reads.
    #[error(
        "`{path}` is not a supported container; expected MP4, M4V, MOV, MKV, WebM, WAV, \
         MP3, FLAC, OGG or M4A"
    )]
    UnsupportedContainer {
        /// The media file.
        path: PathBuf,
    },

    /// The file has no audio stream to transcribe.
    #[error("`{path}` contains no audio track")]
    NoAudioTrack {
        /// The media file.
        path: PathBuf,
    },

    /// `--audio-track` selected a stream that does not exist.
    #[error(
        "audio track {requested} does not exist in `{path}`; the file has {available} audio track(s)"
    )]
    AudioTrackNotFound {
        /// The media file.
        path: PathBuf,
        /// The requested stream index.
        requested: usize,
        /// How many audio streams the file has.
        available: usize,
    },

    /// The audio codec has no pure-Rust decoder (Dolby TrueHD, DTS-HD, ...).
    #[error(
        "the {codec} audio track in `{path}` cannot be decoded in pure Rust; re-run with \
         `--ffmpeg-fallback` to extract it with an FFmpeg binary from `PATH`, or re-encode \
         the track to AAC, Opus, MP3, FLAC, Vorbis or PCM"
    )]
    UnsupportedCodec {
        /// The media file.
        path: PathBuf,
        /// Name of the codec, as identified in the stream.
        codec: String,
    },

    /// The media is protected by digital rights management.
    #[error("`{path}` is encrypted (DRM-protected) and cannot be decoded")]
    EncryptedMedia {
        /// The media file.
        path: PathBuf,
    },

    /// A demuxer or decoder failed on the bitstream.
    #[error("failed to decode `{path}`: {detail}")]
    DecodeFailed {
        /// The media file.
        path: PathBuf,
        /// What the demuxer or decoder rejected.
        detail: String,
    },

    /// The opt-in FFmpeg fallback was enabled but could not deliver audio.
    #[error("the FFmpeg fallback failed: {detail}")]
    FfmpegFallbackFailed {
        /// Why FFmpeg could not be run or produced no audio.
        detail: String,
    },

    // ---- Model files (`qh-cli`, `plan/01` section 4)
    /// The model is not installed and cannot be downloaded in offline mode.
    #[error(
        "model `{model_id}` is not installed in `{model_dir}`; run once with network \
         access to download it, or point `--model-dir` at the directory holding it"
    )]
    ModelNotFound {
        /// Identifier of the missing model.
        model_id: String,
        /// The directory that was searched.
        model_dir: PathBuf,
    },

    /// A model file does not match its published SHA-256 digest.
    #[error(
        "model file `{path}` has SHA-256 {actual}, expected {expected}; delete the file \
         and run again to download it anew"
    )]
    ModelChecksumMismatch {
        /// The file that failed verification.
        path: PathBuf,
        /// The published digest.
        expected: String,
        /// The digest that was computed.
        actual: String,
    },

    /// A model download was interrupted or rejected by the server.
    #[error("failed to download the model from `{url}`: {detail}")]
    ModelDownload {
        /// The URL that could not be fetched.
        url: String,
        /// What went wrong.
        detail: String,
    },

    /// A model file cannot be used by this engine.
    #[error("`{path}` is not a usable model file: {detail}")]
    InvalidModel {
        /// The file that was rejected.
        path: PathBuf,
        /// Why it was rejected.
        detail: String,
    },

    // ---- Subtitle output (`qh-subtitle`, `plan/04` section 2)
    /// The output file already exists and `--overwrite` was not given.
    #[error("`{path}` already exists; pass `--overwrite` to replace it")]
    OutputExists {
        /// The existing file.
        path: PathBuf,
    },

    // ---- Jobs (`qh-cli`, `plan/07`)
    /// The job was cancelled before it finished.
    #[error("job cancelled")]
    JobCancelled,

    /// No job is registered under the given id.
    #[error("no job is registered with id `{job_id}`")]
    JobNotFound {
        /// The unknown job id.
        job_id: String,
    },

    // ---- Engine internals
    /// `--profile` was neither `fast` nor `precision`.
    #[error("unknown engine profile `{input}`; expected `fast` or `precision`")]
    UnknownEngineProfile {
        /// The rejected profile name.
        input: String,
    },

    /// A job key is not 64 hexadecimal digits.
    #[error("`{input}` is not a job key; expected 64 hexadecimal digits")]
    InvalidJobKey {
        /// The rejected text.
        input: String,
    },

    /// Neither an XDG variable nor `HOME` tells the engine where to store its state.
    #[error(
        "cannot locate the qhsub directories: `{var}` is not set and `HOME` is not an absolute path"
    )]
    HomeDirUnset {
        /// The XDG variable that was expected to be set.
        var: &'static str,
    },

    /// An XDG variable holds a relative path, which the specification forbids.
    #[error("`{var}` must be an absolute path, but is `{value}`")]
    XdgVarNotAbsolute {
        /// The offending variable.
        var: &'static str,
        /// The value it held.
        value: String,
    },

    /// The checkpoint log on disk is not a sequence of well-formed records.
    #[error(
        "checkpoint `{path}` is corrupt at line {line}: {detail}; re-run with `--no-resume` \
         to rebuild it"
    )]
    WalCorrupt {
        /// The checkpoint log.
        path: PathBuf,
        /// The 1-based number of the unusable line.
        line: u64,
        /// What is wrong with it.
        detail: String,
    },

    /// A record handed to the checkpoint writer contradicts itself.
    #[error("refusing to write an invalid checkpoint record: {detail}")]
    InvalidWalRecord {
        /// What is wrong with the record.
        detail: String,
    },

    /// Another running `qhsub` process is already writing this job's checkpoint log.
    #[error("checkpoint `{path}` is being written by another running `qhsub` process")]
    WalLocked {
        /// The locked checkpoint log.
        path: PathBuf,
    },

    /// A worker thread panicked.
    #[error("worker thread {worker} panicked: {message}")]
    WorkerPanicked {
        /// The index of the worker thread.
        worker: usize,
        /// The message the panic carried.
        message: String,
    },

    /// A worker pool was configured without any worker.
    #[error("a worker pool needs at least one worker")]
    EmptyWorkerPool,
}

impl Error {
    /// Builds [`Error::FileIo`] for a failure that happened while working on `path`.
    pub fn file_io(
        context: &'static str,
        path: impl Into<PathBuf>,
        source: std::io::Error,
    ) -> Self {
        Self::FileIo {
            context,
            path: path.into(),
            source,
        }
    }
}
