//! Data types exchanged between the pipeline stages (`plan/01`, section 2).

use serde::{Deserialize, Serialize};

use crate::lang::Iso639_1;

/// A run of speech located by the VAD splitter.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechSegment {
    /// Position of the run in the VAD plan; later records refer to it by this id.
    pub id: u32,
    /// Start of the run, in milliseconds from the start of the audio.
    pub start_ms: u64,
    /// End of the run, in milliseconds from the start of the audio.
    pub end_ms: u64,
    /// Half-open range of `16 kHz` mono `f32` samples the run covers in the decoded audio.
    pub pcm_range: (usize, usize),
}

/// A word and the time span it is spoken in.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WordSpan {
    /// The word, as it appears in the segment text.
    pub word: String,
    /// Start of the word, in milliseconds from the start of the audio.
    pub start_ms: u64,
    /// End of the word, in milliseconds from the start of the audio.
    pub end_ms: u64,
    /// Confidence of the alignment, between `0.0` and `1.0`.
    pub prob: f32,
}

/// One transcribed speech segment, kept in the language it was spoken in.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MasterSegment {
    /// Id of the [`SpeechSegment`] this transcript belongs to.
    pub id: u32,
    /// Start of the segment, in milliseconds from the start of the audio.
    pub start_ms: u64,
    /// End of the segment, in milliseconds from the start of the audio.
    pub end_ms: u64,
    /// Language the segment was detected (or forced) to be spoken in.
    pub detected_lang: Iso639_1,
    /// Confidence of the language detection, between `0.0` and `1.0`.
    pub lang_prob: f32,
    /// Transcript in the original spoken language, in Unicode NFC.
    pub text: String,
    /// The words of `text` with their aligned time spans.
    pub words: Vec<WordSpan>,
}

impl MasterSegment {
    /// Validates timestamps and `[0.0, 1.0]` probability invariants.
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.end_ms < self.start_ms {
            return Err(format!("segment {} ends before it starts", self.id));
        }
        if !self.lang_prob.is_finite() || !(0.0..=1.0).contains(&self.lang_prob) {
            return Err(format!(
                "segment {} has an out-of-range language probability",
                self.id
            ));
        }
        for word in &self.words {
            if word.end_ms < word.start_ms {
                return Err(format!("word `{}` ends before it starts", word.word));
            }
            if !word.prob.is_finite() || !(0.0..=1.0).contains(&word.prob) {
                return Err(format!(
                    "word `{}` has an out-of-range probability",
                    word.word
                ));
            }
        }
        Ok(())
    }
}

/// The complete transcript of a job before it is translated.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MasterTranscript {
    /// The transcribed segments, in ascending id order.
    pub segments: Vec<MasterSegment>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::NllbLangCode;

    fn sample() -> MasterSegment {
        MasterSegment {
            id: 14,
            start_ms: 12_000,
            end_ms: 13_400,
            detected_lang: "bn".parse().unwrap(),
            lang_prob: 0.93,
            text: "আজ আকাশে মেঘ".to_owned(),
            words: vec![
                WordSpan {
                    word: "আজ".to_owned(),
                    start_ms: 12_000,
                    end_ms: 12_400,
                    prob: 0.9,
                },
                WordSpan {
                    word: "আকাশে".to_owned(),
                    start_ms: 12_400,
                    end_ms: 12_900,
                    prob: 0.8,
                },
                WordSpan {
                    word: "মেঘ".to_owned(),
                    start_ms: 12_900,
                    end_ms: 13_400,
                    prob: 0.85,
                },
            ],
        }
    }

    #[test]
    fn master_segments_round_trip_through_json() {
        let json = serde_json::to_string(&sample()).unwrap();
        assert_eq!(
            serde_json::from_str::<MasterSegment>(&json).unwrap(),
            sample()
        );
    }

    #[test]
    fn segments_use_the_field_names_of_the_data_contract() {
        let json = serde_json::to_string(&sample()).unwrap();
        // serde_json's Value sorts keys, so the field order is checked on the wire format.
        let fields = [
            "\"id\":",
            "\"start_ms\":",
            "\"end_ms\":",
            "\"detected_lang\":",
            "\"lang_prob\":",
            "\"text\":",
            "\"words\":",
        ];
        let mut last = 0;
        for field in fields {
            let at = json
                .find(field)
                .unwrap_or_else(|| panic!("{field} missing from {json}"));
            assert!(at > last, "{field} is out of order in {json}");
            last = at;
        }
        assert!(json.contains("\"detected_lang\":\"bn\""), "{json}");
    }

    #[test]
    fn speech_segments_round_trip_through_json() {
        let segment = SpeechSegment {
            id: 0,
            start_ms: 500,
            end_ms: 4_000,
            pcm_range: (8_000, 64_000),
        };
        let json = serde_json::to_string(&segment).unwrap();
        assert_eq!(
            json,
            r#"{"id":0,"start_ms":500,"end_ms":4000,"pcm_range":[8000,64000]}"#
        );
        assert_eq!(
            serde_json::from_str::<SpeechSegment>(&json).unwrap(),
            segment
        );
    }

    #[test]
    fn a_segment_carries_the_language_it_was_detected_in() {
        // The Bengali transcript is detected as Bengali and translates into NLLB-200 Bengali.
        let segment = sample();
        assert_eq!(segment.detected_lang.as_str(), "bn");
        assert_eq!(
            segment.detected_lang.nllb_code(),
            Some(NllbLangCode::from_iso("bn").unwrap())
        );
    }
}
