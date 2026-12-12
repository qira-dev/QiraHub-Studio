//! Physical-core parallel ASR pipeline with atomic WAL checkpointing (`plan/03`, §3).

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use qhs_core::{
    Iso639_1,
    contracts::{MasterSegment, MasterTranscript, SpeechSegment},
    threading::CorePool,
    wal::{WalRecord, WalState, WalWriter},
};

use crate::error::{AsrError, Result};
use crate::model::{ChunkDecodeOutput, WhisperModel};

/// Abstraction over a Whisper chunk decoder (enabling both [`WhisperModel`] and deterministic test doubles).
pub trait AsrChunkDecoder: Sync {
    /// Transcribes one `16 kHz` Mono `f32` speech chunk into text + aligned words.
    fn transcribe_chunk(
        &self,
        pcm_16k: &[f32],
        segment: &SpeechSegment,
        force_lang: Option<Iso639_1>,
    ) -> Result<ChunkDecodeOutput>;
}

impl AsrChunkDecoder for WhisperModel {
    fn transcribe_chunk(
        &self,
        pcm_16k: &[f32],
        segment: &SpeechSegment,
        force_lang: Option<Iso639_1>,
    ) -> Result<ChunkDecodeOutput> {
        let dur_ms = segment.end_ms.saturating_sub(segment.start_ms);
        WhisperModel::transcribe_chunk(self, pcm_16k, segment.start_ms, dur_ms, force_lang)
    }
}

/// Runs parallel ASR across `CorePool` workers, skipping segments already present in
/// `wal_state` (on `--resume`) and persisting each completed [`MasterSegment`] atomically to `wal`.
pub fn transcribe_segments<D: AsrChunkDecoder>(
    decoder: &D,
    pcm_16k_full: &[f32],
    segments: &[SpeechSegment],
    force_lang: Option<Iso639_1>,
    wal_state: Option<&WalState>,
    wal: Option<&Mutex<WalWriter>>,
    pool: &CorePool,
) -> Result<MasterTranscript> {
    let mut existing_map: HashMap<u32, MasterSegment> = HashMap::new();
    if let Some(state) = wal_state {
        for seg in state.master_transcript().segments {
            existing_map.insert(seg.id, seg);
        }
    }

    let mut pending = Vec::new();
    let mut completed: Vec<MasterSegment> = Vec::with_capacity(segments.len());
    for seg in segments {
        if let Some(existing) = existing_map.get(&seg.id) {
            completed.push(existing.clone());
        } else {
            pending.push(seg.clone());
        }
    }

    if !pending.is_empty() {
        let cursor = AtomicUsize::new(0);
        let worker_batches = pool.map(|_worker_id| -> Result<Vec<MasterSegment>> {
            let mut local = Vec::new();
            loop {
                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                let Some(seg) = pending.get(idx) else {
                    break;
                };
                let (s, e) = seg.pcm_range;
                if s > e || e > pcm_16k_full.len() {
                    return Err(AsrError::InvalidInput(format!(
                        "segment {} pcm_range ({s}..{e}) out of bounds (len={})",
                        seg.id,
                        pcm_16k_full.len()
                    )));
                }
                let out = decoder.transcribe_chunk(&pcm_16k_full[s..e], seg, force_lang)?;
                if out.suppressed || out.text.trim().is_empty() {
                    continue;
                }
                let master = MasterSegment {
                    id: seg.id,
                    start_ms: seg.start_ms,
                    end_ms: seg.end_ms,
                    detected_lang: out.detected_lang,
                    lang_prob: out.lang_prob,
                    text: out.text,
                    words: out.words,
                };
                if let Some(w_mtx) = wal {
                    let mut w = w_mtx
                        .lock()
                        .map_err(|_| AsrError::InvalidInput("WAL mutex poisoned".to_owned()))?;
                    w.append(&WalRecord::AsrDone {
                        seg_id: master.id,
                        segment: master.clone(),
                    })?;
                }
                local.push(master);
            }
            Ok(local)
        })?;

        for batch in worker_batches {
            completed.extend(batch?);
        }
    }

    completed.sort_by_key(|s| s.id);
    Ok(MasterTranscript {
        segments: completed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qhs_core::contracts::WordSpan;
    use std::path::PathBuf;

    struct MockDecoder;
    impl AsrChunkDecoder for MockDecoder {
        fn transcribe_chunk(
            &self,
            _pcm_16k: &[f32],
            segment: &SpeechSegment,
            force_lang: Option<Iso639_1>,
        ) -> Result<ChunkDecodeOutput> {
            let lang = force_lang.unwrap_or_else(|| "en".parse().unwrap());
            Ok(ChunkDecodeOutput {
                detected_lang: lang,
                lang_prob: 0.96,
                text: format!("segment {}", segment.id),
                words: vec![WordSpan {
                    word: format!("seg{}", segment.id),
                    start_ms: segment.start_ms,
                    end_ms: segment.end_ms,
                    prob: 0.95,
                }],
                no_speech_prob: 0.04,
                avg_logprob: -0.2,
                suppressed: false,
            })
        }
    }

    #[test]
    fn parallel_pipeline_persists_wal_and_resumes_cleanly() {
        let tmp = std::env::temp_dir().join(format!("qhs-asr-pipe-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let wal_path: PathBuf = tmp.join("wal.jsonl");

        let pcm = vec![0.01f32; 64_000];
        let segs = vec![
            SpeechSegment {
                id: 0,
                start_ms: 0,
                end_ms: 1_000,
                pcm_range: (0, 16_000),
            },
            SpeechSegment {
                id: 1,
                start_ms: 1_500,
                end_ms: 3_000,
                pcm_range: (24_000, 48_000),
            },
        ];

        // Simulate segment 0 already persisted in WAL before a crash.
        {
            let mut w = WalWriter::restart(&wal_path).unwrap();
            w.append(&WalRecord::AsrDone {
                seg_id: 0,
                segment: MasterSegment {
                    id: 0,
                    start_ms: 0,
                    end_ms: 1_000,
                    detected_lang: "bn".parse().unwrap(),
                    lang_prob: 0.99,
                    text: "resumed zero".to_owned(),
                    words: vec![],
                },
            })
            .unwrap();
        }

        let state = WalState::load(&wal_path).unwrap();
        assert!(state.is_asr_done(0));
        assert!(!state.is_asr_done(1));

        let pool = CorePool::with_workers(2).unwrap();
        let writer = Mutex::new(WalWriter::resume(&wal_path).unwrap());
        let transcript = transcribe_segments(
            &MockDecoder,
            &pcm,
            &segs,
            None,
            Some(&state),
            Some(&writer),
            &pool,
        )
        .unwrap();
        drop(writer);

        assert_eq!(transcript.segments.len(), 2);
        assert_eq!(transcript.segments[0].text, "resumed zero");
        assert_eq!(transcript.segments[1].text, "segment 1");

        let replayed = WalState::load(&wal_path).unwrap();
        assert!(replayed.is_asr_done(0));
        assert!(replayed.is_asr_done(1));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
