//! The append-only checkpoint log (`wal.jsonl`) that makes long jobs resumable.
//!
//! A job appends one JSON line per finished unit of work, and syncs it to disk
//! before the append returns (`plan/04`, section 3). A crash can therefore only
//! ever truncate the last line; every earlier line is complete. [`WalWriter`]
//! removes such a truncated tail before it appends again, and [`WalState`]
//! replays the log so a resumed job can skip the work that is already done.

use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{
    contracts::{HdrFormat, MasterSegment, MasterTranscript, SpeechSegment},
    error::{Error, Result},
    lang::NllbLangCode,
    time::RationalTime,
};

/// File name of the checkpoint log inside a job directory.
pub const WAL_FILE_NAME: &str = "wal.jsonl";

/// One checkpoint record, in the form it is stored on disk.
///
/// The encoded shape is fixed by the data contract:
///
/// * `{"kind":"vad_plan","segments":[...]}`
/// * `{"kind":"asr_done","seg_id":14,"segment":{...}}`
/// * `{"kind":"tr_done","lang":"ben_Beng","seg_id":14,"text":"..."}`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WalRecord {
    /// The VAD splitter finished and will transcribe these speech segments.
    VadPlan {
        /// Every speech segment of the job.
        segments: Vec<SpeechSegment>,
    },
    /// One speech segment was transcribed.
    AsrDone {
        /// `segment.id`, repeated so the record can be indexed without decoding it.
        seg_id: u32,
        /// The transcript of that segment.
        segment: MasterSegment,
    },
    /// One transcript segment was translated into one target language.
    TrDone {
        /// The language `text` is written in.
        lang: NllbLangCode,
        /// The transcribed segment `text` translates.
        seg_id: u32,
        /// The translation.
        text: String,
    },
    /// Media timeline & HDR checkpoint metadata.
    MediaMeta {
        /// Initial presentation timestamp base.
        pts_base: RationalTime,
        /// Detected HDR / Dolby Vision format.
        hdr_format: HdrFormat,
    },
}

impl WalRecord {
    /// The segment the record is about, if it is about one.
    pub fn seg_id(&self) -> Option<u32> {
        match self {
            Self::VadPlan { .. } | Self::MediaMeta { .. } => None,
            Self::AsrDone { seg_id, .. } | Self::TrDone { seg_id, .. } => Some(*seg_id),
        }
    }

    /// Rejects records that could not be replayed: identifiers that disagree,
    /// negative durations, and probabilities that JSON cannot represent.
    fn check(&self) -> std::result::Result<(), String> {
        match self {
            Self::VadPlan { segments } => {
                let mut ids = Vec::with_capacity(segments.len());
                for segment in segments {
                    if segment.end_ms < segment.start_ms {
                        return Err(format!("segment {} ends before it starts", segment.id));
                    }
                    if segment.pcm_range.0 > segment.pcm_range.1 {
                        return Err(format!("segment {} has a descending PCM range", segment.id));
                    }
                    ids.push(segment.id);
                }
                ids.sort_unstable();
                if let Some(duplicate) = ids.windows(2).find(|pair| pair[0] == pair[1]) {
                    return Err(format!(
                        "segment {} appears twice in the plan",
                        duplicate[0]
                    ));
                }
            }
            Self::AsrDone { seg_id, segment } => {
                if segment.id != *seg_id {
                    return Err(format!(
                        "the record names segment {seg_id} but carries segment {}",
                        segment.id
                    ));
                }
                segment.validate()?;
            }
            Self::TrDone { .. } => {}
            Self::MediaMeta { pts_base, .. } => {
                if pts_base.den == 0 {
                    return Err("pts_base denominator must be non-zero".to_owned());
                }
            }
        }
        Ok(())
    }
}

/// Appends records to a job's checkpoint log.
///
/// Every record becomes one line ending in a newline, written and synced to
/// disk before [`append`](WalWriter::append) returns. The writer holds an
/// exclusive lock on the file, so two `qhs` processes can never append to
/// the same job at once.
#[derive(Debug)]
pub struct WalWriter {
    path: PathBuf,
    file: File,
    line: Vec<u8>,
}

impl WalWriter {
    /// Opens the log of a job that may already have one.
    ///
    /// Complete records are kept. A final line left incomplete by a crash is
    /// removed first, so it cannot merge with the next appended record.
    pub fn resume(path: impl AsRef<Path>) -> Result<Self> {
        Self::open(path.as_ref(), false)
    }

    /// Opens an empty log for a job that starts over (`--no-resume`).
    pub fn restart(path: impl AsRef<Path>) -> Result<Self> {
        Self::open(path.as_ref(), true)
    }

    fn open(path: &Path, truncate: bool) -> Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|source| {
                Error::file_io("cannot create the job directory", parent, source)
            })?;
        }
        let newly_created = !path.exists();
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(|source| Error::file_io("cannot open the checkpoint", path, source))?;
        file.try_lock().map_err(|source| match source {
            std::fs::TryLockError::WouldBlock => Error::WalLocked {
                path: path.to_path_buf(),
            },
            std::fs::TryLockError::Error(source) => {
                Error::file_io("cannot lock the checkpoint", path, source)
            }
        })?;
        let end = if truncate {
            0
        } else {
            complete_records_len(&mut file, path)?
        };
        file.set_len(end)
            .map_err(|source| Error::file_io("cannot repair the checkpoint", path, source))?;
        file.seek(SeekFrom::End(0))
            .map_err(|source| Error::file_io("cannot seek the checkpoint", path, source))?;
        if newly_created {
            // Make the new file's directory entry durable along with its contents.
            if let Some(parent) = path.parent()
                && let Ok(directory) = File::open(parent)
            {
                let _ = directory.sync_all();
            }
        }
        Ok(Self {
            path: path.to_path_buf(),
            file,
            line: Vec::new(),
        })
    }

    /// The path of the log.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Appends one record and syncs it to disk.
    pub fn append(&mut self, record: &WalRecord) -> Result<()> {
        record
            .check()
            .map_err(|detail| Error::InvalidWalRecord { detail })?;
        self.line.clear();
        serde_json::to_writer(&mut self.line, record)?;
        self.line.push(b'\n');
        self.file.write_all(&self.line).map_err(|source| {
            Error::file_io("cannot write to the checkpoint", &self.path, source)
        })?;
        self.file
            .sync_data()
            .map_err(|source| Error::file_io("cannot sync the checkpoint", &self.path, source))?;
        Ok(())
    }
}

/// Everything a job has checkpointed so far.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WalState {
    /// The VAD plan, once it has been written. A later plan replaces an earlier one.
    pub vad_plan: Option<Vec<SpeechSegment>>,
    /// Transcribed segments by segment id. The last record for an id wins.
    pub asr_done: BTreeMap<u32, MasterSegment>,
    /// Translations by target language and segment id.
    pub tr_done: BTreeMap<(NllbLangCode, u32), String>,
    /// Optional rational PTS base recorded by media probing.
    pub media_pts_base: Option<RationalTime>,
    /// Optional HDR / Dolby Vision format recorded by media probing.
    pub hdr_format: Option<HdrFormat>,
}

impl WalState {
    /// Replays the log of a job. A job without a log starts empty.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = match File::open(path) {
            Ok(file) => file,
            Err(source) if source.kind() == io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(source) => return Err(Error::file_io("cannot open the checkpoint", path, source)),
        };
        let mut state = Self::default();
        state.replay_into(BufReader::new(file), path)?;
        Ok(state)
    }

    /// Applies the records of `input` to this state.
    ///
    /// Only newline-terminated lines are records: a final line without its
    /// newline is the write a crash interrupted, and is ignored. A complete
    /// line that is not a valid record is corruption, and is reported.
    fn replay_into(&mut self, mut input: impl BufRead, path: &Path) -> Result<()> {
        const MAX_RECORD_BYTES: usize = 16 * 1024 * 1024;
        let mut line = Vec::new();
        let mut number = 0;
        loop {
            line.clear();
            let read = (&mut input)
                .take((MAX_RECORD_BYTES + 1) as u64)
                .read_until(b'\n', &mut line)
                .map_err(|source| Error::file_io("cannot read the checkpoint", path, source))?;
            if read == 0 {
                return Ok(());
            }
            number += 1;
            if line.len() > MAX_RECORD_BYTES {
                return Err(corrupt(
                    path,
                    number,
                    format!("record exceeds {MAX_RECORD_BYTES} bytes"),
                ));
            }
            if line.last() != Some(&b'\n') {
                // The last write was interrupted before it finished the record.
                return Ok(());
            }
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            let record: WalRecord = serde_json::from_slice(&line)
                .map_err(|source| corrupt(path, number, source.to_string()))?;
            record
                .check()
                .map_err(|detail| corrupt(path, number, detail))?;
            self.apply(record);
        }
    }

    fn apply(&mut self, record: WalRecord) {
        match record {
            WalRecord::VadPlan { segments } => self.vad_plan = Some(segments),
            WalRecord::AsrDone { seg_id, segment } => {
                self.asr_done.insert(seg_id, segment);
            }
            WalRecord::TrDone { lang, seg_id, text } => {
                self.tr_done.insert((lang, seg_id), text);
            }
            WalRecord::MediaMeta {
                pts_base,
                hdr_format,
            } => {
                self.media_pts_base = Some(pts_base);
                self.hdr_format = Some(hdr_format);
            }
        }
    }

    /// Whether the segment has been transcribed.
    pub fn is_asr_done(&self, seg_id: u32) -> bool {
        self.asr_done.contains_key(&seg_id)
    }

    /// Whether the segment has been translated into `lang`.
    pub fn is_translated(&self, lang: NllbLangCode, seg_id: u32) -> bool {
        self.tr_done.contains_key(&(lang, seg_id))
    }

    /// Returns the previously persisted translation for `(lang, seg_id)`, if any.
    pub fn translated_text(&self, lang: NllbLangCode, seg_id: u32) -> Option<&str> {
        self.tr_done.get(&(lang, seg_id)).map(String::as_str)
    }

    /// The transcribed segments, in ascending id order.
    pub fn master_transcript(&self) -> MasterTranscript {
        MasterTranscript {
            segments: self.asr_done.values().cloned().collect(),
        }
    }
}

/// The corruption error for one unusable line of a log.
fn corrupt(path: &Path, line: u64, detail: String) -> Error {
    Error::WalCorrupt {
        path: path.to_path_buf(),
        line,
        detail,
    }
}

/// The offset just past the last complete record, scanning the file backwards.
///
/// A file that holds no newline at all holds no complete record.
fn complete_records_len(file: &mut File, path: &Path) -> Result<u64> {
    let mut end = file
        .metadata()
        .map_err(|source| Error::file_io("cannot read the checkpoint", path, source))?
        .len();
    let mut buffer = [0; 64 * 1024];
    while end > 0 {
        let start = end.saturating_sub(buffer.len() as u64);
        file.seek(SeekFrom::Start(start))
            .map_err(|source| Error::file_io("cannot seek in the checkpoint", path, source))?;
        let mut read = 0;
        while read < buffer.len() {
            let n = file
                .read(&mut buffer[read..])
                .map_err(|source| Error::file_io("cannot read the checkpoint", path, source))?;
            if n == 0 {
                break;
            }
            read += n;
        }
        if let Some(newline) = buffer[..read].iter().rposition(|&byte| byte == b'\n') {
            return Ok(start + newline as u64 + 1);
        }
        end = start;
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{contracts::WordSpan, test_support::TempDir};

    fn speech(id: u32) -> SpeechSegment {
        SpeechSegment {
            id,
            start_ms: 1_000 * u64::from(id),
            end_ms: 1_000 * u64::from(id) + 1_500,
            pcm_range: (16_000 * id as usize, 16_000 * id as usize + 24_000),
        }
    }

    fn master(id: u32, text: &str) -> MasterSegment {
        MasterSegment {
            id,
            start_ms: 1_000 * u64::from(id),
            end_ms: 1_000 * u64::from(id) + 900,
            detected_lang: "en".parse().unwrap(),
            lang_prob: 0.97,
            text: text.to_owned(),
            words: vec![WordSpan {
                word: text.to_owned(),
                start_ms: 1_000 * u64::from(id),
                end_ms: 1_000 * u64::from(id) + 900,
                prob: 0.9,
            }],
        }
    }

    fn bengali() -> NllbLangCode {
        NllbLangCode::from_iso("bn").unwrap()
    }

    fn vad_plan() -> WalRecord {
        WalRecord::VadPlan {
            segments: (0..3).map(speech).collect(),
        }
    }

    #[test]
    fn a_job_without_a_log_starts_empty() {
        let dir = TempDir::new("wal-missing");
        let state = WalState::load(dir.path().join("wal.jsonl")).unwrap();
        assert_eq!(state, WalState::default());
        assert!(!state.is_asr_done(0));
        assert_eq!(state.master_transcript().segments, []);
    }

    #[test]
    fn records_keep_the_wire_format_of_the_specification() {
        assert_eq!(
            serde_json::to_string(&vad_plan()).unwrap(),
            r#"{"kind":"vad_plan","segments":[{"id":0,"start_ms":0,"end_ms":1500,"pcm_range":[0,24000]},{"id":1,"start_ms":1000,"end_ms":2500,"pcm_range":[16000,40000]},{"id":2,"start_ms":2000,"end_ms":3500,"pcm_range":[32000,56000]}]}"#,
        );
        assert_eq!(
            serde_json::to_string(&WalRecord::AsrDone {
                seg_id: 14,
                segment: master(14, "Hello there."),
            })
            .unwrap(),
            concat!(
                r#"{"kind":"asr_done","seg_id":14,"segment":{"id":14,"start_ms":14000,"end_ms":14900,"#,
                r#""detected_lang":"en","lang_prob":0.97,"text":"Hello there.","#,
                r#""words":[{"word":"Hello there.","start_ms":14000,"end_ms":14900,"prob":0.9}]}}"#,
            ),
        );
        assert_eq!(
            serde_json::to_string(&WalRecord::TrDone {
                lang: bengali(),
                seg_id: 14,
                text: "নমস্কার".to_owned(),
            })
            .unwrap(),
            r#"{"kind":"tr_done","lang":"ben_Beng","seg_id":14,"text":"নমস্কার"}"#,
        );
    }

    #[test]
    fn appended_records_are_visible_to_a_new_reader() {
        let dir = TempDir::new("wal-round-trip");
        let path = dir.path().join(WAL_FILE_NAME);
        let mut writer = WalWriter::resume(&path).unwrap();
        writer.append(&vad_plan()).unwrap();
        writer
            .append(&WalRecord::AsrDone {
                seg_id: 1,
                segment: master(1, "one"),
            })
            .unwrap();
        writer
            .append(&WalRecord::TrDone {
                lang: bengali(),
                seg_id: 1,
                text: "এক".to_owned(),
            })
            .unwrap();
        assert_eq!(writer.path(), path);
        drop(writer);

        let state = WalState::load(&path).unwrap();
        assert_eq!(
            state.vad_plan.as_ref().unwrap(),
            &(0..3).map(speech).collect::<Vec<_>>()
        );
        assert!(state.is_asr_done(1));
        assert!(!state.is_asr_done(2));
        assert!(state.is_translated(bengali(), 1));
        assert!(!state.is_translated(bengali(), 2));
        assert_eq!(state.asr_done[&1].text, "one");
        assert_eq!(state.master_transcript().segments.len(), 1);
        assert_eq!(state.master_transcript().segments[0].id, 1);
        assert_eq!(
            state.tr_done[&(bengali(), 1)],
            "এক",
            "Bengali text survives the round trip"
        );
    }

    #[test]
    fn a_crash_during_the_last_write_loses_only_that_record() {
        let dir = TempDir::new("wal-torn-tail");
        let path = dir.path().join(WAL_FILE_NAME);
        let mut writer = WalWriter::resume(&path).unwrap();
        writer
            .append(&WalRecord::AsrDone {
                seg_id: 0,
                segment: master(0, "first"),
            })
            .unwrap();
        writer
            .append(&WalRecord::AsrDone {
                seg_id: 1,
                segment: master(1, "second"),
            })
            .unwrap();
        drop(writer);

        // Simulate the crash: the last line is on disk without its newline.
        let partial = b"{\"kind\":\"asr_done\",\"seg_id\":2,\"segmen";
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        file.write_all(partial).unwrap();
        drop(file);

        let state = WalState::load(&path).unwrap();
        assert!(state.is_asr_done(0));
        assert!(state.is_asr_done(1));
        assert!(!state.is_asr_done(2), "the torn record is not applied");

        // Resuming removes the torn tail, so the next record starts clean.
        let mut writer = WalWriter::resume(&path).unwrap();
        writer
            .append(&WalRecord::AsrDone {
                seg_id: 2,
                segment: master(2, "third"),
            })
            .unwrap();
        drop(writer);
        let state = WalState::load(&path).unwrap();
        assert!(state.is_asr_done(2));
        assert_eq!(state.asr_done[&2].text, "third");
        assert!(
            !fs::read_to_string(&path).unwrap().contains("segmen{"),
            "no merged garbage"
        );
    }

    #[test]
    fn a_log_that_is_only_a_torn_line_replays_as_empty_and_is_repaired() {
        let dir = TempDir::new("wal-only-torn");
        let path = dir.path().join(WAL_FILE_NAME);
        fs::write(&path, b"{\"kind\":\"vad_plan\",\"segme").unwrap();

        assert_eq!(WalState::load(&path).unwrap(), WalState::default());

        let mut writer = WalWriter::resume(&path).unwrap();
        writer.append(&vad_plan()).unwrap();
        drop(writer);
        let contents = fs::read_to_string(&path).unwrap();
        assert!(contents.starts_with("{\"kind\":\"vad_plan\""), "{contents}");
        assert_eq!(contents.lines().count(), 1);
    }

    #[test]
    fn a_complete_but_unusable_line_is_reported_as_corruption() {
        let dir = TempDir::new("wal-corrupt-json");
        let path = dir.path().join(WAL_FILE_NAME);
        let mut writer = WalWriter::resume(&path).unwrap();
        writer
            .append(&WalRecord::AsrDone {
                seg_id: 0,
                segment: master(0, "keep"),
            })
            .unwrap();
        drop(writer);
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        file.write_all(b"this is not a record\n").unwrap();
        drop(file);

        let error = WalState::load(&path).unwrap_err();
        assert!(
            matches!(&error, Error::WalCorrupt { line: 2, .. }),
            "unexpected error: {error:?}"
        );
        assert!(error.to_string().contains("line 2"));
        assert!(error.to_string().contains("--no-resume"), "{error}");
    }

    #[test]
    fn a_record_that_contradicts_itself_is_corruption_on_disk() {
        let dir = TempDir::new("wal-corrupt-record");
        let path = dir.path().join(WAL_FILE_NAME);
        fs::write(
            &path,
            concat!(
                r#"{"kind":"asr_done","seg_id":1,"segment":{"id":2,"start_ms":0,"end_ms":10,"#,
                r#""detected_lang":"en","lang_prob":0.5,"text":"x","words":[]}}"#,
                "\n",
            ),
        )
        .unwrap();

        let error = WalState::load(&path).unwrap_err();
        assert!(matches!(&error, Error::WalCorrupt { line: 1, detail, .. }
            if detail.contains("names segment 1") && detail.contains("carries segment 2")));
    }

    #[test]
    fn the_writer_rejects_invalid_records_before_they_reach_disk() {
        let dir = TempDir::new("wal-invalid-record");
        let path = dir.path().join(WAL_FILE_NAME);
        let mut writer = WalWriter::resume(&path).unwrap();
        writer
            .append(&WalRecord::AsrDone {
                seg_id: 0,
                segment: master(0, "keep"),
            })
            .unwrap();

        let mismatched = WalRecord::AsrDone {
            seg_id: 1,
            segment: master(2, "mismatch"),
        };
        let error = writer.append(&mismatched).unwrap_err();
        assert!(
            matches!(&error, Error::InvalidWalRecord { detail } if detail.contains("segment 1"))
        );
        let backwards = WalRecord::AsrDone {
            seg_id: 1,
            segment: MasterSegment {
                start_ms: 100,
                end_ms: 50,
                ..master(1, "backwards")
            },
        };
        assert!(writer.append(&backwards).is_err());
        let infinite = WalRecord::AsrDone {
            seg_id: 1,
            segment: MasterSegment {
                lang_prob: f32::NAN,
                ..master(1, "nan")
            },
        };
        assert!(writer.append(&infinite).is_err());

        drop(writer);
        let state = WalState::load(&path).unwrap();
        assert!(state.is_asr_done(0));
        assert!(!state.is_asr_done(1), "nothing invalid was written");
    }

    #[test]
    fn a_vad_plan_may_not_repeat_a_segment_id() {
        let dir = TempDir::new("wal-duplicate-plan");
        let path = dir.path().join(WAL_FILE_NAME);
        let mut writer = WalWriter::resume(&path).unwrap();
        let duplicated = WalRecord::VadPlan {
            segments: vec![speech(0), speech(0)],
        };
        let error = writer.append(&duplicated).unwrap_err();
        assert!(matches!(&error, Error::InvalidWalRecord { detail } if detail.contains("twice")));
    }

    #[test]
    fn the_last_record_for_a_segment_wins() {
        let dir = TempDir::new("wal-last-wins");
        let path = dir.path().join(WAL_FILE_NAME);
        let mut writer = WalWriter::resume(&path).unwrap();
        writer
            .append(&WalRecord::AsrDone {
                seg_id: 0,
                segment: master(0, "first take"),
            })
            .unwrap();
        writer
            .append(&WalRecord::AsrDone {
                seg_id: 0,
                segment: master(0, "second take"),
            })
            .unwrap();
        writer
            .append(&WalRecord::TrDone {
                lang: bengali(),
                seg_id: 0,
                text: "প্রথম".to_owned(),
            })
            .unwrap();
        writer
            .append(&WalRecord::TrDone {
                lang: bengali(),
                seg_id: 0,
                text: "দ্বিতীয়".to_owned(),
            })
            .unwrap();
        drop(writer);

        let state = WalState::load(&path).unwrap();
        assert_eq!(state.asr_done.len(), 1);
        assert_eq!(state.asr_done[&0].text, "second take");
        assert_eq!(state.tr_done[&(bengali(), 0)], "দ্বিতীয়");
    }

    #[test]
    fn later_vad_plans_replace_earlier_ones() {
        let dir = TempDir::new("wal-plan-replace");
        let path = dir.path().join(WAL_FILE_NAME);
        let mut writer = WalWriter::resume(&path).unwrap();
        writer.append(&vad_plan()).unwrap();
        writer
            .append(&WalRecord::VadPlan {
                segments: vec![speech(7)],
            })
            .unwrap();
        drop(writer);
        let state = WalState::load(&path).unwrap();
        assert_eq!(state.vad_plan.unwrap(), vec![speech(7)]);
    }

    #[test]
    fn blank_lines_are_skipped() {
        let dir = TempDir::new("wal-blank-lines");
        let path = dir.path().join(WAL_FILE_NAME);
        let mut writer = WalWriter::resume(&path).unwrap();
        writer
            .append(&WalRecord::AsrDone {
                seg_id: 0,
                segment: master(0, "kept"),
            })
            .unwrap();
        drop(writer);
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        file.write_all(b"\n\n").unwrap();
        drop(file);
        let state = WalState::load(&path).unwrap();
        assert!(state.is_asr_done(0));
    }

    #[test]
    fn restarting_discards_earlier_records() {
        let dir = TempDir::new("wal-restart");
        let path = dir.path().join(WAL_FILE_NAME);
        let mut writer = WalWriter::resume(&path).unwrap();
        writer
            .append(&WalRecord::AsrDone {
                seg_id: 0,
                segment: master(0, "discarded"),
            })
            .unwrap();
        drop(writer);

        let mut writer = WalWriter::restart(&path).unwrap();
        writer
            .append(&WalRecord::AsrDone {
                seg_id: 1,
                segment: master(1, "kept"),
            })
            .unwrap();
        drop(writer);
        let state = WalState::load(&path).unwrap();
        assert!(!state.is_asr_done(0));
        assert!(state.is_asr_done(1));
        assert_eq!(fs::read_to_string(&path).unwrap().lines().count(), 1);
    }

    #[test]
    fn a_second_writer_on_the_same_log_is_rejected() {
        let dir = TempDir::new("wal-locked");
        let path = dir.path().join(WAL_FILE_NAME);
        let writer = WalWriter::resume(&path).unwrap();
        match WalWriter::resume(&path) {
            Err(Error::WalLocked { path: locked }) => assert_eq!(locked, path),
            other => panic!("expected the log to be locked, got {other:?}"),
        }
        drop(writer);

        // The lock is released when the writer is dropped.
        assert!(WalWriter::resume(&path).is_ok());
    }

    #[test]
    fn nested_job_directories_are_created() {
        let dir = TempDir::new("wal-nested");
        let path = dir.path().join("jobs").join("key").join(WAL_FILE_NAME);
        let mut writer = WalWriter::resume(&path).unwrap();
        writer
            .append(&WalRecord::AsrDone {
                seg_id: 0,
                segment: master(0, "stored"),
            })
            .unwrap();
        drop(writer);
        assert!(WalState::load(&path).unwrap().is_asr_done(0));
    }

    #[test]
    fn a_large_log_is_repaired_from_its_last_complete_record() {
        let dir = TempDir::new("wal-large");
        let path = dir.path().join(WAL_FILE_NAME);
        let mut writer = WalWriter::resume(&path).unwrap();
        for id in 0..2_000 {
            writer
                .append(&WalRecord::AsrDone {
                    seg_id: id,
                    segment: master(id, "line"),
                })
                .unwrap();
        }
        drop(writer);

        // Cut the file inside the last record, past the last complete newline.
        let mut contents = fs::read(&path).unwrap();
        contents.truncate(contents.len() - 3);
        fs::write(&path, &contents).unwrap();

        let state = WalState::load(&path).unwrap();
        assert!(state.is_asr_done(1_998));
        assert!(!state.is_asr_done(1_999), "the truncated record is ignored");
    }
}
