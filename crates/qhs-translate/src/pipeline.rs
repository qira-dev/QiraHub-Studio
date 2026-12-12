//! Multi-target translation pipeline with same-language passthrough & WAL checkpointing.

use std::sync::Mutex;

use qhs_core::{
    Iso639_1, NllbLangCode,
    contracts::{MasterSegment, MasterTranscript},
    wal::{WalRecord, WalState, WalWriter},
};
use serde::{Deserialize, Serialize};

use crate::error::{Result, TranslateError};
use crate::window::{TextTranslator, WINDOW_CORE_LINES, translate_window_with_fallback};

/// One translated segment preserving exact master timing and source metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranslatedSegment {
    pub id: u32,
    pub start_ms: u64,
    pub end_ms: u64,
    pub detected_lang: Iso639_1,
    pub source_text: String,
    pub translated_text: String,
}

/// Complete translated track for one target language (`NllbLangCode`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranslatedTrackSegments {
    pub target_lang: NllbLangCode,
    pub segments: Vec<TranslatedSegment>,
}

/// Translates `master` into all `target_langs`, applying:
/// - WAL `--resume` skip (`wal_state.translated_text(lang, seg.id)`)
/// - Same-language passthrough (`seg.detected_lang.nllb_code() == Some(target_lang)`)
/// - 3–5 line sliding context window + 1-by-1 fallback recovery
/// - Atomic `WalRecord::TrDone` persistence
pub fn translate_transcript<T: TextTranslator>(
    translator: &T,
    master: &MasterTranscript,
    target_langs: &[NllbLangCode],
    wal_state: Option<&WalState>,
    wal: Option<&Mutex<WalWriter>>,
) -> Result<Vec<TranslatedTrackSegments>> {
    let mut tracks = Vec::with_capacity(target_langs.len());

    for &target_lang in target_langs {
        let mut out_segs: Vec<Option<TranslatedSegment>> = vec![None; master.segments.len()];
        let mut pending_indices: Vec<usize> = Vec::new();

        for (idx, seg) in master.segments.iter().enumerate() {
            // 1. Check WAL resume cache
            if let Some(state) = wal_state
                && let Some(prev) = state.translated_text(target_lang, seg.id)
            {
                out_segs[idx] = Some(TranslatedSegment {
                    id: seg.id,
                    start_ms: seg.start_ms,
                    end_ms: seg.end_ms,
                    detected_lang: seg.detected_lang,
                    source_text: seg.text.clone(),
                    translated_text: prev.to_owned(),
                });
                continue;
            }

            // 2. Same-language passthrough optimization
            if seg.detected_lang.nllb_code() == Some(target_lang) {
                record_wal(wal, target_lang, seg.id, &seg.text)?;
                out_segs[idx] = Some(TranslatedSegment {
                    id: seg.id,
                    start_ms: seg.start_ms,
                    end_ms: seg.end_ms,
                    detected_lang: seg.detected_lang,
                    source_text: seg.text.clone(),
                    translated_text: seg.text.clone(),
                });
                continue;
            }

            pending_indices.push(idx);
        }

        // Group pending segments into contiguous runs sharing the same detected source language
        let mut pos = 0usize;
        while pos < pending_indices.len() {
            let first_idx = pending_indices[pos];
            let src_iso = master.segments[first_idx].detected_lang;
            let src_nllb = match src_iso.nllb_code() {
                Some(code) => code,
                None => NllbLangCode::from_tag("eng_Latn")?,
            };

            let mut end = pos + 1;
            while end < pending_indices.len()
                && end - pos < WINDOW_CORE_LINES
                && master.segments[pending_indices[end]].detected_lang == src_iso
                && pending_indices[end] == pending_indices[end - 1] + 1
            {
                end += 1;
            }

            let batch_indices = &pending_indices[pos..end];
            let core_lines: Vec<&str> = batch_indices
                .iter()
                .map(|&i| master.segments[i].text.as_str())
                .collect();

            let prev_ctx = first_idx
                .checked_sub(1)
                .and_then(|pi| master.segments.get(pi))
                .filter(|s| s.detected_lang == src_iso)
                .map(|s| s.text.as_str());
            let last_idx = *batch_indices.last().unwrap_or(&first_idx);
            let next_ctx = master
                .segments
                .get(last_idx + 1)
                .filter(|s| s.detected_lang == src_iso)
                .map(|s| s.text.as_str());

            let translated_lines = translate_window_with_fallback(
                translator,
                &core_lines,
                prev_ctx,
                next_ctx,
                src_nllb,
                target_lang,
            )?;

            for (&seg_idx, translated_text) in batch_indices.iter().zip(translated_lines) {
                let seg: &MasterSegment = &master.segments[seg_idx];
                record_wal(wal, target_lang, seg.id, &translated_text)?;
                out_segs[seg_idx] = Some(TranslatedSegment {
                    id: seg.id,
                    start_ms: seg.start_ms,
                    end_ms: seg.end_ms,
                    detected_lang: seg.detected_lang,
                    source_text: seg.text.clone(),
                    translated_text,
                });
            }

            pos = end;
        }

        let segments = out_segs
            .into_iter()
            .enumerate()
            .map(|(i, opt)| {
                opt.ok_or_else(|| {
                    TranslateError::InvalidInput(format!("missing translated segment at index {i}"))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        tracks.push(TranslatedTrackSegments {
            target_lang,
            segments,
        });
    }

    Ok(tracks)
}

fn record_wal(
    wal: Option<&Mutex<WalWriter>>,
    lang: NllbLangCode,
    seg_id: u32,
    text: &str,
) -> Result<()> {
    if let Some(mtx) = wal {
        let mut w = mtx
            .lock()
            .map_err(|_| TranslateError::InvalidInput("WAL mutex poisoned".to_owned()))?;
        w.append(&WalRecord::TrDone {
            lang,
            seg_id,
            text: text.to_owned(),
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct EchoTranslator;
    impl TextTranslator for EchoTranslator {
        fn translate(&self, input: &str, _src: NllbLangCode, tgt: NllbLangCode) -> Result<String> {
            // Return marked lines verbatim with target prefix
            let lines: Vec<String> = input
                .lines()
                .map(|l| {
                    if let Some(rest) = l.strip_prefix("[L")
                        && let Some((num, body)) = rest.split_once("] ")
                    {
                        format!("[L{num}] {}:{}", tgt.as_str(), body)
                    } else {
                        format!("{}:{}", tgt.as_str(), l)
                    }
                })
                .collect();
            Ok(lines.join("\n"))
        }
    }

    #[test]
    fn passthrough_mixed_langs_and_wal_resume_preserve_100_percent_timing() {
        let tmp = std::env::temp_dir().join(format!("qhs-tr-pipe-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let wal_path: PathBuf = tmp.join("wal.jsonl");

        let bn: NllbLangCode = "ben_Beng".parse().unwrap();
        let ar: NllbLangCode = "arb_Arab".parse().unwrap();
        let zh: NllbLangCode = "zho_Hans".parse().unwrap();

        let master = MasterTranscript {
            segments: vec![
                MasterSegment {
                    id: 0,
                    start_ms: 0,
                    end_ms: 1_000,
                    detected_lang: "bn".parse().unwrap(),
                    lang_prob: 0.99,
                    text: "আজ আকাশ নীল".to_owned(),
                    words: vec![],
                },
                MasterSegment {
                    id: 1,
                    start_ms: 1_200,
                    end_ms: 2_500,
                    detected_lang: "en".parse().unwrap(),
                    lang_prob: 0.98,
                    text: "Hello world".to_owned(),
                    words: vec![],
                },
            ],
        };

        // Pre-populate WAL with zho_Hans seg 1 to test resume
        {
            let mut w = WalWriter::restart(&wal_path).unwrap();
            w.append(&WalRecord::TrDone {
                lang: zh,
                seg_id: 1,
                text: "你好世界".to_owned(),
            })
            .unwrap();
        }
        let state = WalState::load(&wal_path).unwrap();
        let writer = Mutex::new(WalWriter::resume(&wal_path).unwrap());

        let tracks = translate_transcript(
            &EchoTranslator,
            &master,
            &[bn, ar, zh],
            Some(&state),
            Some(&writer),
        )
        .unwrap();
        drop(writer);

        assert_eq!(tracks.len(), 3);
        // Same-language passthrough for seg 0 -> bn
        assert_eq!(tracks[0].segments[0].translated_text, "আজ আকাশ নীল");
        assert_eq!(
            tracks[0].segments[1].translated_text,
            "ben_Beng:Hello world"
        );
        // Arabic got both translated
        assert_eq!(tracks[1].segments[0].translated_text, "arb_Arab:আজ আকাশ নীল");
        // Chinese resumed seg 1 from WAL
        assert_eq!(tracks[2].segments[1].translated_text, "你好世界");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
