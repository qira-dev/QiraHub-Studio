//! Pure-Rust SentencePiece BPE/Unigram Tokenizer for NLLB-200 (`256,206` vocab).

use std::collections::HashMap;

use qhs_core::NllbLangCode;

use crate::error::{Result, TranslateError};

const SPIECE_SPACE: char = '\u{2581}'; // '▁'

/// NLLB-200 SentencePiece tokenizer with FLORES-200 language token mapping.
#[derive(Debug, Clone)]
pub struct NllbTokenizer {
    vocab: Vec<String>,
    scores: Vec<f32>,
    token_to_id: HashMap<String, u32>,
    pub bos_id: u32,
    pub pad_id: u32,
    pub eos_id: u32,
    pub unk_id: u32,
    lang_to_id: HashMap<String, u32>,
}

impl NllbTokenizer {
    /// Builds an NLLB-200 tokenizer from GGUF `tokenizer.ggml.tokens` and optional `scores`.
    pub fn from_vocab(vocab: Vec<String>, scores: Option<Vec<f32>>) -> Result<Self> {
        if vocab.is_empty() {
            return Err(TranslateError::Tokenizer(
                "empty NLLB vocabulary".to_owned(),
            ));
        }
        let scores = scores.unwrap_or_else(|| vec![0.0f32; vocab.len()]);
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut lang_to_id = HashMap::new();

        for (idx, tok) in vocab.iter().enumerate() {
            let id = u32::try_from(idx)
                .map_err(|_| TranslateError::Tokenizer("vocab exceeds u32::MAX".to_owned()))?;
            token_to_id.insert(tok.clone(), id);
            // FLORES-200 tags look like `eng_Latn`, `ben_Beng`, `arb_Arab`, etc.
            if tok.len() == 8 && tok.as_bytes()[3] == b'_' {
                lang_to_id.insert(tok.clone(), id);
            }
        }

        let bos_id = token_to_id.get("<s>").copied().unwrap_or(0);
        let pad_id = token_to_id.get("<pad>").copied().unwrap_or(1);
        let eos_id = token_to_id.get("</s>").copied().unwrap_or(2);
        let unk_id = token_to_id.get("<unk>").copied().unwrap_or(3);

        Ok(Self {
            vocab,
            scores,
            token_to_id,
            bos_id,
            pad_id,
            eos_id,
            unk_id,
            lang_to_id,
        })
    }

    /// Vocabulary size (`256,206` for NLLB-200).
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Looks up the token ID for a FLORES-200 [`NllbLangCode`].
    #[must_use]
    pub fn lang_token_id(&self, lang: NllbLangCode) -> Option<u32> {
        self.lang_to_id.get(lang.as_str()).copied()
    }

    /// Encodes `text` with SentencePiece `'▁'` whitespace normalization and greedy longest/scored matching.
    #[must_use]
    pub fn encode(&self, text: &str, src_lang: NllbLangCode) -> Vec<u32> {
        let mut ids = Vec::new();
        if let Some(lang_id) = self.lang_token_id(src_lang) {
            ids.push(lang_id);
        }

        let trimmed = text.trim();
        if !trimmed.is_empty() {
            let mut normalized = String::with_capacity(trimmed.len() + 4);
            normalized.push(SPIECE_SPACE);
            let mut prev_space = true;
            for ch in trimmed.chars() {
                if ch.is_whitespace() {
                    if !prev_space {
                        normalized.push(SPIECE_SPACE);
                        prev_space = true;
                    }
                } else {
                    normalized.push(ch);
                    prev_space = false;
                }
            }

            // Greedy Viterbi / max-score substring segmentation over UTF-8 char boundaries.
            let chars: Vec<(usize, char)> = normalized.char_indices().collect();
            let n = chars.len();
            let mut best_score = vec![f32::NEG_INFINITY; n + 1];
            let mut best_prev = vec![(0usize, self.unk_id); n + 1];
            best_score[0] = 0.0;

            for i in 0..n {
                if !best_score[i].is_finite() {
                    continue;
                }
                let start_byte = chars[i].0;
                // Max piece length 32 chars for fast linear-time encoding
                let max_j = (i + 32).min(n);
                let mut matched_any = false;
                for j in (i + 1)..=max_j {
                    let end_byte = if j < n { chars[j].0 } else { normalized.len() };
                    let piece = &normalized[start_byte..end_byte];
                    if let Some(&tok_id) = self.token_to_id.get(piece) {
                        matched_any = true;
                        let sc = best_score[i]
                            + self.scores.get(tok_id as usize).copied().unwrap_or(0.0)
                            + (j - i) as f32 * 0.01;
                        if sc > best_score[j] {
                            best_score[j] = sc;
                            best_prev[j] = (i, tok_id);
                        }
                    }
                }
                if !matched_any {
                    let sc = best_score[i] - 100.0;
                    if sc > best_score[i + 1] {
                        best_score[i + 1] = sc;
                        best_prev[i + 1] = (i, self.unk_id);
                    }
                }
            }

            let mut rev = Vec::new();
            let mut pos = n;
            while pos > 0 {
                let (prev, id) = best_prev[pos];
                rev.push(id);
                pos = prev;
            }
            rev.reverse();
            ids.extend(rev);
        }

        ids.push(self.eos_id);
        ids
    }

    /// Decodes output token IDs back into clean UTF-8 text (skipping control & language tokens).
    #[must_use]
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in ids {
            if id == self.bos_id || id == self.eos_id || id == self.pad_id || id == self.unk_id {
                continue;
            }
            let Some(piece) = self.vocab.get(id as usize) else {
                continue;
            };
            if self.lang_to_id.contains_key(piece) {
                continue;
            }
            for ch in piece.chars() {
                if ch == SPIECE_SPACE {
                    out.push(' ');
                } else {
                    out.push(ch);
                }
            }
        }
        out.trim().to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_and_decodes_sentencepiece_with_flores_tags() {
        let vocab = vec![
            "<s>".to_owned(),
            "<pad>".to_owned(),
            "</s>".to_owned(),
            "<unk>".to_owned(),
            "\u{2581}Hello".to_owned(),
            "\u{2581}world".to_owned(),
            "eng_Latn".to_owned(),
            "ben_Beng".to_owned(),
        ];
        let tok = NllbTokenizer::from_vocab(vocab, None).unwrap();
        let eng: NllbLangCode = "eng_Latn".parse().unwrap();
        let ids = tok.encode("Hello world", eng);
        assert_eq!(ids, vec![6, 4, 5, 2]);
        assert_eq!(tok.decode(&ids), "Hello world");
    }
}
