//! Whisper BPE Tokenizer & Special Token Registry (`plan/03`, section 3).

use std::collections::HashMap;

use qhs_core::Iso639_1;

use crate::error::{AsrError, Result};

/// Whisper special token IDs and language token mapping.
#[derive(Debug, Clone)]
pub struct WhisperTokenizer {
    vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    pub eot: u32,
    pub sot: u32,
    pub transcribe: u32,
    pub translate: u32,
    pub no_speech: u32,
    pub no_timestamps: u32,
    pub timestamp_begin: u32,
    lang_tokens: Vec<(Iso639_1, u32)>,
}

impl WhisperTokenizer {
    /// Builds a tokenizer from GGUF `tokenizer.ggml.tokens` strings.
    pub fn from_vocab(vocab: Vec<String>) -> Result<Self> {
        if vocab.is_empty() {
            return Err(AsrError::Tokenizer("empty Whisper vocabulary".to_owned()));
        }
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (idx, tok) in vocab.iter().enumerate() {
            let id = u32::try_from(idx)
                .map_err(|_| AsrError::Tokenizer("vocab exceeds u32::MAX".to_owned()))?;
            token_to_id.insert(tok.clone(), id);
        }

        let find_req = |name: &str| -> Result<u32> {
            token_to_id
                .get(name)
                .copied()
                .ok_or_else(|| AsrError::Tokenizer(format!("missing special token `{name}`")))
        };

        let eot = find_req("<|endoftext|>")?;
        let sot = find_req("<|startoftranscript|>")?;
        let transcribe = find_req("<|transcribe|>")?;
        let translate = find_req("<|translate|>")?;
        let no_speech = find_req("<|nocaptions|>")
            .or_else(|_| find_req("<|nospeech|>"))
            .unwrap_or(eot);
        let no_timestamps = find_req("<|notimestamps|>")?;
        let timestamp_begin = find_req("<|0.00|>").unwrap_or(no_timestamps + 1);

        let mut lang_tokens = Vec::new();
        for (tok, &id) in &token_to_id {
            if let Some(inner) = tok.strip_prefix("<|").and_then(|s| s.strip_suffix("|>"))
                && (inner.len() == 2 || inner.len() == 3)
                && inner.bytes().all(|b| b.is_ascii_lowercase())
                && let Ok(iso) = inner.parse::<Iso639_1>()
            {
                lang_tokens.push((iso, id));
            }
        }
        lang_tokens.sort_by_key(|(_, id)| *id);

        Ok(Self {
            vocab,
            token_to_id,
            eot,
            sot,
            transcribe,
            translate,
            no_speech,
            no_timestamps,
            timestamp_begin,
            lang_tokens,
        })
    }

    /// Looks up a token ID by exact token string.
    #[must_use]
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Vocabulary size (`51866` for `v3-turbo`, `51865` for `small`).
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Returns `(Iso639_1, token_id)` pairs for all Whisper language tokens.
    #[must_use]
    pub fn language_tokens(&self) -> &[(Iso639_1, u32)] {
        &self.lang_tokens
    }

    /// Looks up the Whisper token ID for an [`Iso639_1`] language code.
    #[must_use]
    pub fn language_token_id(&self, lang: Iso639_1) -> Option<u32> {
        self.lang_tokens
            .iter()
            .find(|(code, _)| *code == lang)
            .map(|(_, id)| *id)
    }

    /// Returns `true` if `id` is a special control or timestamp token (`>= eot`).
    #[must_use]
    pub fn is_special(&self, id: u32) -> bool {
        id >= self.eot
    }

    /// Decodes a single non-special token ID into its UTF-8 piece (converting GPT-2 byte-level `'Ġ'` -> `' '`).
    #[must_use]
    pub fn decode_piece(&self, id: u32) -> String {
        if self.is_special(id) {
            return String::new();
        }
        let Some(raw) = self.vocab.get(id as usize) else {
            return String::new();
        };
        gpt2_bytes_to_utf8(raw)
    }

    /// Decodes a sequence of token IDs into trimmed UTF-8 text (skipping special/timestamp tokens).
    #[must_use]
    pub fn decode_tokens(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in ids {
            if !self.is_special(id) {
                out.push_str(&self.decode_piece(id));
            }
        }
        out.trim().to_owned()
    }
}

/// Converts GPT-2/Whisper byte-level BPE unicode representation back to UTF-8.
fn gpt2_bytes_to_utf8(s: &str) -> String {
    let mut bytes = Vec::with_capacity(s.len());
    for ch in s.chars() {
        if let Some(b) = unicode_to_gpt2_byte(ch) {
            bytes.push(b);
        } else {
            let mut buf = [0u8; 4];
            bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn unicode_to_gpt2_byte(ch: char) -> Option<u8> {
    let cp = ch as u32;
    match cp {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => Some(cp as u8),
        0x0100..=0x0143 => {
            let idx = cp - 0x0100;
            // Maps the 68 non-printable bytes in 0..=255 in exact GPT-2 order.
            const NON_PRINTABLE: [u8; 68] = [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 127, 128, 129, 130, 131, 132, 133, 134,
                135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150,
                151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 173,
            ];
            NON_PRINTABLE.get(idx as usize).copied()
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_special_and_language_tokens_and_decodes_gpt2_spaces() {
        let vocab = vec![
            "Hello".to_owned(),
            "Ġworld".to_owned(),
            "<|endoftext|>".to_owned(),
            "<|startoftranscript|>".to_owned(),
            "<|en|>".to_owned(),
            "<|bn|>".to_owned(),
            "<|translate|>".to_owned(),
            "<|transcribe|>".to_owned(),
            "<|nospeech|>".to_owned(),
            "<|notimestamps|>".to_owned(),
            "<|0.00|>".to_owned(),
        ];
        let tok = WhisperTokenizer::from_vocab(vocab).unwrap();
        assert_eq!(tok.decode_tokens(&[3, 4, 7, 9, 0, 1, 2]), "Hello world");
        assert_eq!(tok.language_tokens().len(), 2);
        assert_eq!(tok.language_token_id("bn".parse().unwrap()), Some(5));
    }
}
