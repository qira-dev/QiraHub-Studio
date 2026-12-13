//! Language identifiers shared by ASR, translation and subtitle rendering.
//!
//! Two identifiers travel through the engine:
//!
//! * [`Iso639_1`] — the spoken language of a transcript segment, as Whisper's
//!   language detection reports it.
//! * [`NllbLangCode`] — one of the 202 languages the `nllb-200-distilled-600M`
//!   model translates between, named by a tag such as `ben_Beng`.
//!
//! [`NllbLangCode::from_iso`] maps the ISO 639-1/2/3 codes users type on the
//! command line onto those tags, and [`Iso639_1::nllb_code`] maps a detected
//! language onto the tag the translation model needs for it.

mod table;

use std::{fmt, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

use crate::error::{Error, Result};
use table::{ISO_639_1_ROWS, ISO_KEYS, NLLB_ROWS};

/// The writing system of a language, by its ISO 15924 code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Script {
    /// Arabic.
    Arab,
    /// Armenian.
    Armn,
    /// Bengali.
    Beng,
    /// Cyrillic.
    Cyrl,
    /// Devanagari.
    Deva,
    /// Ethiopic.
    Ethi,
    /// Georgian.
    Geor,
    /// Greek.
    Grek,
    /// Gujarati.
    Gujr,
    /// Gurmukhi.
    Guru,
    /// Hangul.
    Hang,
    /// Han, simplified.
    Hans,
    /// Han, traditional.
    Hant,
    /// Hebrew.
    Hebr,
    /// Japanese.
    Jpan,
    /// Khmer.
    Khmr,
    /// Kannada.
    Knda,
    /// Lao.
    Laoo,
    /// Latin.
    Latn,
    /// Malayalam.
    Mlym,
    /// Myanmar.
    Mymr,
    /// Oriya.
    Orya,
    /// Sinhala.
    Sinh,
    /// Tamil.
    Taml,
    /// Telugu.
    Telu,
    /// Tifinagh.
    Tfng,
    /// Thai.
    Thai,
    /// Tibetan.
    Tibt,
}

impl Script {
    /// The ISO 15924 code of the script, as it appears in an NLLB-200 tag.
    pub const fn code(self) -> &'static str {
        match self {
            Self::Arab => "Arab",
            Self::Armn => "Armn",
            Self::Beng => "Beng",
            Self::Cyrl => "Cyrl",
            Self::Deva => "Deva",
            Self::Ethi => "Ethi",
            Self::Geor => "Geor",
            Self::Grek => "Grek",
            Self::Gujr => "Gujr",
            Self::Guru => "Guru",
            Self::Hang => "Hang",
            Self::Hans => "Hans",
            Self::Hant => "Hant",
            Self::Hebr => "Hebr",
            Self::Jpan => "Jpan",
            Self::Khmr => "Khmr",
            Self::Knda => "Knda",
            Self::Laoo => "Laoo",
            Self::Latn => "Latn",
            Self::Mlym => "Mlym",
            Self::Mymr => "Mymr",
            Self::Orya => "Orya",
            Self::Sinh => "Sinh",
            Self::Taml => "Taml",
            Self::Telu => "Telu",
            Self::Tfng => "Tfng",
            Self::Thai => "Thai",
            Self::Tibt => "Tibt",
        }
    }

    /// Whether text in this script is laid out right to left.
    pub const fn is_right_to_left(self) -> bool {
        matches!(self, Self::Arab | Self::Hebr)
    }

    /// The script with the given ISO 15924 code, if the language table uses it.
    fn from_code(code: &str) -> Option<Self> {
        Some(match code {
            "Arab" => Self::Arab,
            "Armn" => Self::Armn,
            "Beng" => Self::Beng,
            "Cyrl" => Self::Cyrl,
            "Deva" => Self::Deva,
            "Ethi" => Self::Ethi,
            "Geor" => Self::Geor,
            "Grek" => Self::Grek,
            "Gujr" => Self::Gujr,
            "Guru" => Self::Guru,
            "Hang" => Self::Hang,
            "Hans" => Self::Hans,
            "Hant" => Self::Hant,
            "Hebr" => Self::Hebr,
            "Jpan" => Self::Jpan,
            "Khmr" => Self::Khmr,
            "Knda" => Self::Knda,
            "Laoo" => Self::Laoo,
            "Latn" => Self::Latn,
            "Mlym" => Self::Mlym,
            "Mymr" => Self::Mymr,
            "Orya" => Self::Orya,
            "Sinh" => Self::Sinh,
            "Taml" => Self::Taml,
            "Telu" => Self::Telu,
            "Tfng" => Self::Tfng,
            "Thai" => Self::Thai,
            "Tibt" => Self::Tibt,
            _ => return None,
        })
    }
}

/// One of the languages the NLLB-200 translation model supports.
///
/// A value is always a tag from the model's language table, such as `ben_Beng`
/// or `eng_Latn`. It can only be created through [`NllbLangCode::from_tag`],
/// [`NllbLangCode::from_iso`] or deserialization, all of which look the tag up.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NllbLangCode {
    tag: &'static str,
    name: &'static str,
    iso639_1: Option<&'static str>,
}

impl NllbLangCode {
    /// Looks a language up by its NLLB-200 tag, ignoring ASCII case.
    ///
    /// `ben_Beng`, `BEN_BENG` and `ben_beng` all select Bengali.
    pub fn from_tag(tag: &str) -> Result<Self> {
        let normalized = normalize_tag(tag).ok_or_else(|| unknown_tag(tag))?;
        let index = NLLB_ROWS
            .binary_search_by(|row| row.0.as_bytes().cmp(&normalized))
            .map_err(|_| unknown_tag(tag))?;
        Ok(Self::at(index))
    }

    /// Looks a language up by an NLLB-200 tag or by an ISO 639-1, 639-2 or 639-3 code.
    ///
    /// Where a language is written in several scripts, the tag selects the
    /// script (`zho_Hans`); an ISO code selects the standard variety (`zh` and
    /// `cmn` both give Simplified Chinese). A bare ISO 639-3 code that the model
    /// shares between several languages, such as `ace`, is
    /// [`Error::AmbiguousLanguageCode`]; name the script instead.
    pub fn from_iso(code: &str) -> Result<Self> {
        if let Ok(language) = Self::from_tag(code) {
            return Ok(language);
        }
        if let Some(language) = Self::from_key(code) {
            return Ok(language);
        }
        Err(match Self::tags_sharing_language_code(code) {
            Some(candidates) => Error::AmbiguousLanguageCode {
                input: code.to_owned(),
                candidates,
            },
            None => unknown_tag(code),
        })
    }

    /// Every language of the translation model, in ascending tag order.
    pub fn all() -> impl ExactSizeIterator<Item = Self> {
        (0..NLLB_ROWS.len()).map(Self::at)
    }

    /// The NLLB-200 tag, such as `ben_Beng`.
    pub const fn as_str(self) -> &'static str {
        self.tag
    }

    /// The English name of the language, such as `Bengali`.
    pub const fn name(self) -> &'static str {
        self.name
    }

    /// The ISO 639-3 code of the language: the first three letters of the tag.
    pub fn iso639_3(self) -> &'static str {
        &self.tag[..3]
    }

    /// The ISO 639-1 code of the language, when it has one.
    ///
    /// The code belongs to the language the tag directly represents: `zho_Hans`
    /// is `zh`, while `arb_Arab` (Modern Standard Arabic) is `ar` but `arz_Arab`
    /// (Egyptian Arabic), a variety without a code of its own, is `None`.
    pub fn iso639_1(self) -> Option<Iso639_1> {
        self.iso639_1.and_then(Iso639_1::from_code)
    }

    /// The script the language is written in.
    pub fn script(self) -> Script {
        Script::from_code(&self.tag[4..])
            .expect("every NLLB-200 tag in the language table names a known script")
    }

    /// Whether the language is written right to left.
    pub fn is_right_to_left(self) -> bool {
        self.script().is_right_to_left()
    }

    /// The language stored at `index` of the language table.
    fn at(index: usize) -> Self {
        let (tag, name, iso639_1, _) = &NLLB_ROWS[index];
        Self {
            tag,
            name,
            iso639_1: *iso639_1,
        }
    }

    /// The language an ISO identifier is a lookup key of.
    fn from_key(code: &str) -> Option<Self> {
        let (_, tag) = ISO_KEYS.get(index_of(&ISO_KEYS, code)?)?;
        Self::from_tag(tag).ok()
    }

    /// The tags whose ISO 639-3 part is `code`, joined for an error message, if
    /// the model has several of them.
    fn tags_sharing_language_code(code: &str) -> Option<String> {
        let (folded, len) = fold_ascii(code)?;
        if len != 3 {
            return None;
        }
        let first = NLLB_ROWS.partition_point(|row| row.0.as_bytes()[..3] < folded[..]);
        let shared = NLLB_ROWS[first..]
            .iter()
            .take_while(|row| row.0.as_bytes()[..3] == folded[..])
            .map(|row| row.0)
            .collect::<Vec<_>>();
        (shared.len() > 1).then(|| shared.join(", "))
    }
}

/// A language code of the ISO 639-1 registry, as Whisper's language detection emits it.
///
/// Whisper reports one language per transcript segment with a two-letter code
/// such as `en` or `bn`. Three of its codes lie outside the registry and are
/// accepted alongside it: `haw` (Hawaiian) and `yue` (Cantonese), which have no
/// ISO 639-1 code, and `jw` (Javanese), a retired ISO 639-1 code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Iso639_1 {
    code: &'static str,
    name: &'static str,
}

impl Iso639_1 {
    /// The ISO 639-1 code, such as `en`.
    pub const fn as_str(self) -> &'static str {
        self.code
    }

    /// The English name of the language, such as `English`.
    pub const fn name(self) -> &'static str {
        self.name
    }

    /// The NLLB-200 language that represents this language to the translation model.
    ///
    /// The result is `None` for a language the model does not translate, such
    /// as Breton (`br`), Hawaiian (`haw`) or Latin (`la`).
    pub fn nllb_code(self) -> Option<NllbLangCode> {
        NllbLangCode::from_key(self.code)
    }

    /// The language with the given code, ignoring ASCII case.
    fn from_code(code: &str) -> Option<Self> {
        let (code, name) = ISO_639_1_ROWS.get(index_of(&ISO_639_1_ROWS, code)?)?;
        Some(Self { code, name })
    }
}

impl fmt::Display for NllbLangCode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.tag)
    }
}

impl FromStr for NllbLangCode {
    type Err = Error;

    fn from_str(tag: &str) -> Result<Self> {
        Self::from_tag(tag)
    }
}

impl fmt::Display for Iso639_1 {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.code)
    }
}

impl FromStr for Iso639_1 {
    type Err = Error;

    fn from_str(code: &str) -> Result<Self> {
        Self::from_code(code).ok_or_else(|| Error::UnknownIso6391 {
            input: code.to_owned(),
        })
    }
}

impl Serialize for NllbLangCode {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.tag)
    }
}

impl<'de> Deserialize<'de> for NllbLangCode {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let tag = String::deserialize(deserializer)?;
        NllbLangCode::from_tag(&tag).map_err(de::Error::custom)
    }
}

impl Serialize for Iso639_1 {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.code)
    }
}

impl<'de> Deserialize<'de> for Iso639_1 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let code = String::deserialize(deserializer)?;
        Iso639_1::from_code(&code)
            .ok_or_else(|| de::Error::custom(Error::UnknownIso6391 { input: code }))
    }
}

/// The error for a text that names no language of the translation model.
fn unknown_tag(input: &str) -> Error {
    Error::UnknownNllbLangCode {
        input: input.to_owned(),
    }
}

/// Re-cases a tag into the spelling of the language table: `BEN_BENG` becomes `ben_Beng`.
///
/// Returns `None` for anything but three ASCII letters, an underscore and a
/// four-letter script code.
fn normalize_tag(tag: &str) -> Option<[u8; 8]> {
    let bytes = tag.as_bytes();
    if bytes.len() != 8
        || bytes[3] != b'_'
        || !bytes[..3].iter().all(u8::is_ascii_alphabetic)
        || !bytes[4..].iter().all(u8::is_ascii_alphabetic)
    {
        return None;
    }
    let mut normalized = [0; 8];
    for (index, &byte) in bytes.iter().enumerate() {
        let letter = byte.to_ascii_lowercase();
        normalized[index] = if index == 4 {
            letter.to_ascii_uppercase()
        } else {
            letter
        };
    }
    Some(normalized)
}

/// Lower-cases an identifier of one to three ASCII letters into a stack buffer.
fn fold_ascii(code: &str) -> Option<([u8; 3], usize)> {
    let bytes = code.as_bytes();
    if bytes.is_empty() || bytes.len() > 3 || !bytes.iter().all(u8::is_ascii_alphabetic) {
        return None;
    }
    let mut folded = [0; 3];
    for (slot, &byte) in folded.iter_mut().zip(bytes) {
        *slot = byte.to_ascii_lowercase();
    }
    Some((folded, bytes.len()))
}

/// The position of `code` in a table sorted by its first column, ignoring ASCII case.
fn index_of(rows: &[(&'static str, &'static str)], code: &str) -> Option<usize> {
    let (folded, len) = fold_ascii(code)?;
    rows.binary_search_by(|(known, _)| known.as_bytes().cmp(&folded[..len]))
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The language tokens of the `whisper-large-v3-turbo` tokenizer.
    const WHISPER_LANGUAGES: [&str; 100] = [
        "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", //
        "br", "bs", "ca", "cs", "cy", "da", "de", "el", "en", "es", //
        "et", "eu", "fa", "fi", "fo", "fr", "gl", "gu", "ha", "haw", //
        "he", "hi", "hr", "ht", "hu", "hy", "id", "is", "it", "ja", //
        "jw", "ka", "kk", "km", "kn", "ko", "la", "lb", "ln", "lo", //
        "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt", //
        "my", "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt", //
        "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn", "so", "sq", //
        "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl", //
        "tr", "tt", "uk", "ur", "uz", "vi", "yi", "yo", "yue", "zh", //
    ];

    fn tag(name: &str) -> NllbLangCode {
        NllbLangCode::from_tag(name).unwrap()
    }

    #[test]
    fn the_model_has_202_languages_sorted_by_tag() {
        let all: Vec<NllbLangCode> = NllbLangCode::all().collect();
        assert_eq!(all.len(), 202);
        assert_eq!(NllbLangCode::all().len(), 202);
        assert!(
            all.windows(2)
                .all(|pair| pair[0].as_str() < pair[1].as_str())
        );
        assert_eq!(all.first().unwrap().as_str(), "ace_Arab");
        assert_eq!(all.last().unwrap().as_str(), "zul_Latn");
    }

    #[test]
    fn every_language_describes_itself_consistently() {
        for language in NllbLangCode::all() {
            let name = language.as_str();
            assert_eq!(name.len(), 8, "{name}");
            assert_eq!(&name.as_bytes()[..3], language.iso639_3().as_bytes());
            assert_eq!(name.as_bytes()[3], b'_', "{name}");
            assert_eq!(&name[4..], language.script().code(), "{name}");
            assert_eq!(
                Script::from_code(language.script().code()),
                Some(language.script()),
                "{name}"
            );
            assert_eq!(
                language.is_right_to_left(),
                matches!(language.script(), Script::Arab | Script::Hebr),
                "{name}"
            );
            assert!(!language.name().is_empty(), "{name}");
            assert_eq!(language.to_string(), name);
            assert_eq!(name.parse::<NllbLangCode>().unwrap(), language, "{name}");
            assert_eq!(NllbLangCode::from_iso(name).unwrap(), language, "{name}");

            if let Some(iso) = language.iso639_1() {
                assert!(iso.nllb_code().is_some(), "{name}");
                assert_eq!(
                    NllbLangCode::from_iso(iso.as_str()).unwrap().iso639_1(),
                    Some(iso),
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn every_iso_identifier_selects_exactly_one_language() {
        assert!(ISO_KEYS.windows(2).all(|pair| pair[0].0 < pair[1].0));
        for (key, expected) in ISO_KEYS {
            assert!(key.is_ascii(), "{key}");
            assert_eq!(
                NllbLangCode::from_iso(key).unwrap().as_str(),
                expected,
                "{key}"
            );
            assert_eq!(
                NllbLangCode::from_iso(&key.to_ascii_uppercase())
                    .unwrap()
                    .as_str(),
                expected
            );
        }
    }

    #[test]
    fn the_iso639_1_registry_is_sorted_and_distinct() {
        assert_eq!(ISO_639_1_ROWS.len(), 188);
        assert!(ISO_639_1_ROWS.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert_eq!(
            NllbLangCode::all()
                .filter(|language| language.iso639_1().is_some())
                .count(),
            133
        );
    }

    #[test]
    fn iso_codes_map_onto_the_tags_named_in_the_specification() {
        let cases = [
            ("bn", "ben_Beng"),
            ("en", "eng_Latn"),
            ("es", "spa_Latn"),
            ("ar", "arb_Arab"),
            ("hi", "hin_Deva"),
            ("zh", "zho_Hans"),
            ("ja", "jpn_Jpan"),
            ("fr", "fra_Latn"),
            ("de", "deu_Latn"),
            ("ru", "rus_Cyrl"),
        ];
        for (code, expected) in cases {
            assert_eq!(
                NllbLangCode::from_iso(code).unwrap().as_str(),
                expected,
                "{code}"
            );
        }
    }

    #[test]
    fn iso639_2_and_iso639_3_codes_select_the_standard_variety_of_their_language() {
        let cases = [
            ("ben", "ben_Beng"),
            ("fra", "fra_Latn"),
            ("fre", "fra_Latn"),
            ("deu", "deu_Latn"),
            ("ger", "deu_Latn"),
            ("ara", "arb_Arab"),
            ("arb", "arb_Arab"),
            ("cmn", "zho_Hans"),
            ("chi", "zho_Hans"),
            ("zho", "zho_Hans"),
            ("yue", "yue_Hant"),
            ("ks", "kas_Arab"),
            ("kas", "kas_Arab"),
            ("nb", "nob_Latn"),
            ("nn", "nno_Latn"),
            ("jv", "jav_Latn"),
            ("jw", "jav_Latn"),
            ("tt", "tat_Cyrl"),
            ("ckb", "ckb_Arab"),
            ("prs", "prs_Arab"),
        ];
        for (code, expected) in cases {
            assert_eq!(
                NllbLangCode::from_iso(code).unwrap().as_str(),
                expected,
                "{code}"
            );
        }
    }

    #[test]
    fn codes_shared_by_several_scripts_are_ambiguous() {
        for (code, scripts) in [
            ("ace", ["ace_Arab", "ace_Latn"]),
            ("bjn", ["bjn_Arab", "bjn_Latn"]),
            ("knc", ["knc_Arab", "knc_Latn"]),
            ("taq", ["taq_Latn", "taq_Tfng"]),
        ] {
            let error = NllbLangCode::from_iso(code).unwrap_err();
            let Error::AmbiguousLanguageCode { input, candidates } = &error else {
                panic!("{code} should be ambiguous, got {error:?}");
            };
            assert_eq!(input, code);
            for script in scripts {
                assert!(candidates.contains(script), "{code}: {candidates}");
                assert_eq!(NllbLangCode::from_iso(script).unwrap().as_str(), script);
            }
        }
        assert!(NllbLangCode::from_iso("zho_Hant").is_ok());
    }

    #[test]
    fn languages_the_model_does_not_translate_are_rejected() {
        for code in [
            "haw", "la", "br", "rm", "ku", "qu", "zz", "", "toolong", "bengali", "en-GB",
        ] {
            let error = NllbLangCode::from_iso(code).unwrap_err();
            assert!(
                matches!(&error, Error::UnknownNllbLangCode { input } if input == code),
                "{code}: {error:?}"
            );
            assert!(error.to_string().contains("NLLB-200"), "{code}: {error}");
        }
    }

    #[test]
    fn a_collective_code_without_a_single_variety_stays_unmapped() {
        // Kurdish is written in two scripts by the model; `ku` must not pick one silently.
        assert_eq!("ku".parse::<Iso639_1>().unwrap().nllb_code(), None);
        assert_eq!(tag("kmr_Latn").iso639_1(), None);
        assert_eq!(tag("ckb_Arab").iso639_1(), None);
        // Tibetan and Cantonese are spoken languages the model does translate.
        assert_eq!(
            "bo".parse::<Iso639_1>().unwrap().nllb_code(),
            Some(tag("bod_Tibt"))
        );
        assert_eq!(
            "yue".parse::<Iso639_1>().unwrap().nllb_code(),
            Some(tag("yue_Hant"))
        );
    }

    #[test]
    fn lookups_ignore_ascii_case() {
        assert_eq!(tag("BEN_BENG"), tag("ben_Beng"));
        assert_eq!(tag("ben_beng"), tag("ben_Beng"));
        assert_eq!(NllbLangCode::from_iso("BN").unwrap(), tag("ben_Beng"));
        assert_eq!(NllbLangCode::from_iso("Ben").unwrap(), tag("ben_Beng"));
        assert_eq!(NllbLangCode::from_iso("ZHO_HANS").unwrap(), tag("zho_Hans"));
        assert_eq!("EN".parse::<Iso639_1>().unwrap().as_str(), "en");
    }

    #[test]
    fn malformed_tags_are_rejected() {
        for bad in [
            "ben_Beng ",
            " ben_Beng",
            "benbeng",
            "ben-Beng",
            "ben_Bengali",
            "be_Beng",
            "ben_Bengali",
        ] {
            let error = NllbLangCode::from_tag(bad).unwrap_err();
            assert!(matches!(&error, Error::UnknownNllbLangCode { input } if input == bad));
        }
        for bad in ["eng_Latn1", "1ng_Latn", "eng_L@tn", "еng_Latn"] {
            assert!(NllbLangCode::from_tag(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn iso639_1_codes_are_validated_against_the_registry() {
        let english = "en".parse::<Iso639_1>().unwrap();
        assert_eq!(english.as_str(), "en");
        assert_eq!(english.name(), "English");
        assert_eq!(english.to_string(), "en");
        assert_eq!(english.nllb_code(), Some(tag("eng_Latn")));

        // The two identifiers of Whisper that are outside the ISO 639-1 registry.
        assert_eq!(
            "jw".parse::<Iso639_1>().unwrap().nllb_code(),
            Some(tag("jav_Latn"))
        );
        assert_eq!("yue".parse::<Iso639_1>().unwrap().name(), "Cantonese");

        for bad in ["xx", "", "eng", "english", "e", "e1"] {
            let error = bad.parse::<Iso639_1>().unwrap_err();
            assert!(
                matches!(&error, Error::UnknownIso6391 { input } if input == bad),
                "{bad}"
            );
        }
    }

    #[test]
    fn every_language_whisper_can_detect_is_represented() {
        for code in WHISPER_LANGUAGES {
            let language = code
                .parse::<Iso639_1>()
                .unwrap_or_else(|error| panic!("{code}: {error}"));
            // Languages the translation model does not cover: Hawaiian, Latin and
            // Breton have no NLLB-200 language in the distilled 600M model.
            let expected = match code {
                "br" | "haw" | "la" => None,
                _ => Some(()),
            };
            assert_eq!(language.nllb_code().map(|_| ()), expected, "{code}");
        }
    }

    #[test]
    fn the_right_to_left_languages_of_the_specification_are_detected() {
        for name in ["arb_Arab", "urd_Arab", "heb_Hebr", "pes_Arab"] {
            assert!(tag(name).is_right_to_left(), "{name}");
            assert_eq!(tag(name).script().code(), &name[4..]);
        }
        for name in ["eng_Latn", "ben_Beng", "zho_Hans", "rus_Cyrl", "jpn_Jpan"] {
            assert!(!tag(name).is_right_to_left(), "{name}");
        }
    }

    #[test]
    fn languages_report_their_names_and_scripts() {
        let bengali = tag("ben_Beng");
        assert_eq!(bengali.name(), "Bengali");
        assert_eq!(bengali.script(), Script::Beng);
        assert_eq!(bengali.iso639_3(), "ben");
        assert_eq!(bengali.iso639_1().unwrap().as_str(), "bn");

        assert_eq!(tag("zho_Hans").script(), Script::Hans);
        assert_eq!(tag("zho_Hant").script(), Script::Hant);
        assert_eq!(tag("kor_Hang").name(), "Korean");
        assert_eq!(tag("sat_Beng").name(), "Santali (Bengali script)");
    }

    #[test]
    fn language_codes_serialize_as_their_tags() {
        assert_eq!(
            serde_json::to_string(&tag("ben_Beng")).unwrap(),
            r#""ben_Beng""#
        );
        assert_eq!(
            serde_json::to_string(&"bn".parse::<Iso639_1>().unwrap()).unwrap(),
            r#""bn""#
        );

        assert_eq!(
            serde_json::from_str::<NllbLangCode>(r#""ben_Beng""#).unwrap(),
            tag("ben_Beng")
        );
        assert_eq!(
            serde_json::from_str::<Iso639_1>(r#""yue""#).unwrap(),
            "yue".parse::<Iso639_1>().unwrap()
        );
        assert!(serde_json::from_str::<NllbLangCode>(r#""xxx_Yyyy""#).is_err());
        assert!(serde_json::from_str::<Iso639_1>(r#""xx""#).is_err());
        assert!(serde_json::from_str::<NllbLangCode>(r#"42"#).is_err());
    }
}
