//! The engine profiles users choose between with `--profile`.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// The trade-off between transcription speed and precision.
///
/// Both profiles translate with the same NLLB-200 model; they differ in the
/// Whisper model that produces the master transcript (`plan/01`, section 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineProfile {
    /// `whisper-small`: the ultra-fast mode, for a real-time factor of at most `0.06`.
    Fast,
    /// `whisper-large-v3-turbo`: the default, for a word error rate of at most `8%`.
    Precision,
}

impl EngineProfile {
    /// The profile as it is spelled on the command line and in the MCP schema.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Precision => "precision",
        }
    }

    /// The identifier of the Whisper model the profile transcribes with.
    pub const fn asr_model_id(self) -> &'static str {
        match self {
            Self::Fast => "whisper-small",
            Self::Precision => "whisper-large-v3-turbo",
        }
    }
}

impl fmt::Display for EngineProfile {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for EngineProfile {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "fast" => Ok(Self::Fast),
            "precision" => Ok(Self::Precision),
            _ => Err(Error::UnknownEngineProfile {
                input: text.to_owned(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip_regardless_of_case_and_padding() {
        for profile in [EngineProfile::Fast, EngineProfile::Precision] {
            assert_eq!(profile.to_string(), profile.as_str());
            assert_eq!(profile.as_str().parse::<EngineProfile>().unwrap(), profile);
            assert_eq!(
                profile
                    .as_str()
                    .to_uppercase()
                    .parse::<EngineProfile>()
                    .unwrap(),
                profile
            );
        }
        assert_eq!(
            " Precision ".parse::<EngineProfile>().unwrap(),
            EngineProfile::Precision
        );
    }

    #[test]
    fn unknown_profiles_are_rejected_with_the_given_name() {
        let error = "turbo".parse::<EngineProfile>().unwrap_err();
        assert!(matches!(error, Error::UnknownEngineProfile { ref input } if input == "turbo"));
        assert!(error.to_string().contains("`fast` or `precision`"));
    }

    #[test]
    fn profiles_serialize_with_their_command_line_names() {
        assert_eq!(
            serde_json::to_string(&EngineProfile::Fast).unwrap(),
            "\"fast\""
        );
        assert_eq!(
            serde_json::to_string(&EngineProfile::Precision).unwrap(),
            "\"precision\""
        );
        assert_eq!(
            serde_json::from_str::<EngineProfile>("\"precision\"").unwrap(),
            EngineProfile::Precision
        );
        assert!(serde_json::from_str::<EngineProfile>("\"Fast\"").is_err());
    }

    #[test]
    fn each_profile_transcribes_with_its_own_model() {
        assert_eq!(EngineProfile::Fast.asr_model_id(), "whisper-small");
        assert_eq!(
            EngineProfile::Precision.asr_model_id(),
            "whisper-large-v3-turbo"
        );
    }
}
