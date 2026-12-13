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

/// Video HDR / Dolby Vision transfer and dynamic-metadata profile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HdrFormat {
    /// Standard Dynamic Range (BT.709 / BT.601).
    #[default]
    Sdr,
    /// HDR10 static SMPTE ST 2084 (PQ) + ST 2086 / MaxCLL.
    Hdr10,
    /// HDR10+ dynamic SMPTE ST 2094-40 (ITU-T T.35 SEI).
    Hdr10Plus,
    /// Hybrid Log-Gamma (ARIB STD-B67 / BT.2100).
    Hlg,
    /// Dolby Vision (`dvcC` / `dvvC` configuration box).
    DolbyVision {
        /// Dolby Vision profile (e.g., 5, 7, 8).
        profile: u8,
        /// Dolby Vision level.
        level: u8,
        /// Whether RPU NAL units (NAL 62) are present.
        rpu_present: bool,
        /// Whether Enhancement Layer NAL units (NAL 63) are present.
        el_present: bool,
        /// Base-layer signal compatibility ID.
        bl_signal_compat_id: u8,
    },
}

/// Verbatim Dolby Vision container configuration (`dvcC` / `dvvC`) and layer flags.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DolbyVisionMeta {
    /// Raw `dvcC` or `dvvC` configuration payload bytes.
    pub dvcc_raw: Vec<u8>,
    /// Whether Reference Picture Unit (RPU) metadata is present.
    pub rpu_present: bool,
    /// Whether an Enhancement Layer (EL) is present.
    pub el_present: bool,
}

/// Supported pure-Rust audio codec profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioCodecProfile {
    /// Dolby Digital (AC-3, A/52).
    Ac3,
    /// Dolby Digital Plus (E-AC-3).
    Eac3,
    /// Dolby Digital Plus with Joint Object Coding (Atmos JOC).
    Eac3AtmosJoc,
    /// DTS Coherent Acoustics Core.
    DtsCore,
    /// DTS-ES (Extended Surround).
    DtsEs,
    /// DTS 96/24.
    Dts9624,
    /// DTS-HD High Resolution Audio.
    DtsHdHr,
    /// DTS-HD Master Audio (XLL lossless).
    DtsHdMa,
    /// Dolby TrueHD (lossless).
    TrueHd,
    /// Dolby TrueHD with Atmos object audio.
    TrueHdAtmos,
    /// Meridian Lossless Packing (DVD-Audio MLP).
    Mlp,
    /// Windows Media Audio v1 (`0x0160`).
    WmaV1,
    /// Windows Media Audio v2 (`0x0161`).
    WmaV2,
    /// Windows Media Audio Professional (`0x0162`).
    WmaPro,
    /// Windows Media Audio Lossless (`0x0163`).
    WmaLossless,
    /// Advanced Audio Coding (AAC-LC / HE-AAC).
    Aac,
    /// Opus.
    Opus,
    /// Free Lossless Audio Codec.
    Flac,
    /// Apple Lossless Audio Codec.
    Alac,
    /// MPEG-1/2 Layer III.
    Mp3,
    /// Ogg Vorbis.
    Vorbis,
    /// Uncompressed Linear PCM.
    Pcm,
}

/// Bitmask of discrete speaker positions (up to 16 channels / 7.1.4 / 9.1.6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpeakerMask(pub u32);

impl SpeakerMask {
    /// Front Left.
    pub const FL: u32 = 1 << 0;
    /// Front Right.
    pub const FR: u32 = 1 << 1;
    /// Front Center.
    pub const FC: u32 = 1 << 2;
    /// Low Frequency Effects.
    pub const LFE: u32 = 1 << 3;
    /// Back Left.
    pub const BL: u32 = 1 << 4;
    /// Back Right.
    pub const BR: u32 = 1 << 5;
    /// Side Left.
    pub const SL: u32 = 1 << 6;
    /// Side Right.
    pub const SR: u32 = 1 << 7;
    /// Top Front Left.
    pub const TFL: u32 = 1 << 8;
    /// Top Front Right.
    pub const TFR: u32 = 1 << 9;
    /// Top Back Left.
    pub const TBL: u32 = 1 << 10;
    /// Top Back Right.
    pub const TBR: u32 = 1 << 11;
    /// Front Left of Center.
    pub const FLC: u32 = 1 << 12;
    /// Front Right of Center.
    pub const FRC: u32 = 1 << 13;
    /// Top Side Left.
    pub const TSL: u32 = 1 << 14;
    /// Top Side Right.
    pub const TSR: u32 = 1 << 15;

    /// 1.0 Mono.
    pub const MONO: Self = Self(Self::FC);
    /// 2.0 Stereo.
    pub const STEREO: Self = Self(Self::FL | Self::FR);
    /// 5.1 Surround.
    pub const SURROUND_5_1: Self =
        Self(Self::FL | Self::FR | Self::FC | Self::LFE | Self::BL | Self::BR);
    /// 7.1 Surround.
    pub const SURROUND_7_1: Self = Self(
        Self::FL | Self::FR | Self::FC | Self::LFE | Self::BL | Self::BR | Self::SL | Self::SR,
    );
    /// 7.1.4 Atmos Bed.
    pub const ATMOS_7_1_4: Self = Self(
        Self::SURROUND_7_1.0 | Self::TFL | Self::TFR | Self::TBL | Self::TBR,
    );
    /// 9.1.6 Atmos Bed (16 channels).
    pub const ATMOS_9_1_6: Self = Self(
        Self::ATMOS_7_1_4.0 | Self::FLC | Self::FRC | Self::TSL | Self::TSR,
    );

    /// Number of active speaker channels in the mask.
    #[must_use]
    pub const fn channel_count(self) -> u8 {
        self.0.count_ones() as u8
    }
}

/// Metadata extracted for an audio track, preserving codec loudness/DRC tags.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioTrackMeta {
    /// Codec profile.
    pub codec: AudioCodecProfile,
    /// Dialogue normalization (`dialnorm` in dBFS, e.g. `-31..=-1`), if present.
    pub dialnorm_db: Option<i8>,
    /// Dynamic range control gain in dB, if present.
    pub dynrng_db: Option<f32>,
    /// Discrete speaker layout mask.
    pub speaker_mask: SpeakerMask,
    /// Native sample rate in Hz (`44100`, `48000`, `96000`, `192000`, etc.).
    pub sample_rate: u32,
    /// Native bit depth (`16`, `24`, `32`).
    pub bit_depth: u8,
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
