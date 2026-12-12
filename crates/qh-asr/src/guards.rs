//! Anti-hallucination and repetition loop guards (`plan/03`, section 3).

/// Standard Whisper temperature fallback ladder.
pub const TEMPERATURE_LADDER: [f32; 4] = [0.0, 0.2, 0.4, 0.6];

/// Default threshold above which `compression_ratio` triggers temperature fallback.
pub const MAX_COMPRESSION_RATIO: f32 = 2.4;

/// `no_speech_prob` threshold paired with `MIN_AVG_LOGPROB` for silence suppression.
pub const NO_SPEECH_PROB_THRESHOLD: f32 = 0.65;

/// `avg_logprob` threshold paired with `NO_SPEECH_PROB_THRESHOLD`.
pub const MIN_AVG_LOGPROB: f32 = -1.0;

/// Minimum `no_speech_prob` required before applying the known silence-hallucination blacklist.
pub const BLACKLIST_NO_SPEECH_THRESHOLD: f32 = 0.45;

/// Minimum consecutive repetitions of a `2..=6`-word n-gram that triggers loop abort.
pub const NGRAM_LOOP_REPEAT_LIMIT: usize = 4;

/// Known Whisper silence hallucination phrases (matched case-insensitively on trimmed text).
const SILENCE_HALLUCINATION_BLACKLIST: &[&str] = &[
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "subscribe to my channel",
    "subtitles by",
    "amara.org",
    "mbc 뉴스",
    "시청해주셔서 감사합니다",
    "ご視聴ありがとうございました",
    "подписывайтесь на канал",
    "সাবস্ক্রাইব করুন",
];

/// Outcome of evaluating anti-hallucination guards on a decoded chunk attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardVerdict {
    /// Decoded segment passed all guards.
    Accept,
    /// Segment is likely silence/non-speech; suppress completely (emit 0 cues).
    SuppressSilence,
    /// Repetitive or looping decode detected; retry at next temperature in ladder.
    RetryHigherTemperature,
}

/// Pure-Rust LZ77-style compression ratio (`input_bytes / compressed_bytes_est`).
///
/// Mirrors zlib's `compression_ratio` heuristic without any C `zlib` dependency.
#[must_use]
pub fn compression_ratio(text: &str) -> f32 {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return 1.0;
    }
    let mut i = 0usize;
    let mut out_units = 0usize;
    while i < bytes.len() {
        let window_start = i.saturating_sub(256);
        let mut best_len = 0usize;
        for j in window_start..i {
            let mut m = 0usize;
            while i + m < bytes.len() && m < 32 && bytes[j + (m % (i - j))] == bytes[i + m] {
                m += 1;
            }
            if m > best_len {
                best_len = m;
            }
        }
        if best_len >= 3 {
            // 2-byte (offset, length) token
            out_units += 2;
            i += best_len;
        } else {
            out_units += 1;
            i += 1;
        }
    }
    bytes.len() as f32 / (out_units.max(1) as f32)
}

/// Returns `true` if any `2..=6`-word n-gram repeats `>= NGRAM_LOOP_REPEAT_LIMIT` consecutive times.
#[must_use]
pub fn has_ngram_repetition_loop(text: &str) -> bool {
    let words: Vec<String> = text
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();

    if words.len() < 2 * NGRAM_LOOP_REPEAT_LIMIT {
        return false;
    }

    for n in 2..=6 {
        if words.len() < n * NGRAM_LOOP_REPEAT_LIMIT {
            continue;
        }
        for start in 0..=words.len() - n * NGRAM_LOOP_REPEAT_LIMIT {
            let pat = &words[start..start + n];
            let mut reps = 1usize;
            let mut pos = start + n;
            while pos + n <= words.len() && &words[pos..pos + n] == pat {
                reps += 1;
                if reps >= NGRAM_LOOP_REPEAT_LIMIT {
                    return true;
                }
                pos += n;
            }
        }
    }
    false
}

/// Returns `true` if `text` matches a known silence hallucination phrase.
#[must_use]
pub fn is_blacklisted_hallucination(text: &str) -> bool {
    let norm = text
        .trim()
        .trim_matches(|c: char| !c.is_alphanumeric() && c != ' ')
        .to_lowercase();
    if norm.is_empty() {
        return true;
    }
    SILENCE_HALLUCINATION_BLACKLIST
        .iter()
        .any(|&phrase| norm == phrase || (norm.len() <= phrase.len() + 8 && norm.contains(phrase)))
}

/// Evaluates all mandatory anti-hallucination & loop guards (`plan/03`, §3).
#[must_use]
pub fn evaluate_guards(text: &str, no_speech_prob: f32, avg_logprob: f32) -> GuardVerdict {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return GuardVerdict::SuppressSilence;
    }
    if no_speech_prob > NO_SPEECH_PROB_THRESHOLD && avg_logprob < MIN_AVG_LOGPROB {
        return GuardVerdict::SuppressSilence;
    }
    if no_speech_prob > BLACKLIST_NO_SPEECH_THRESHOLD && is_blacklisted_hallucination(trimmed) {
        return GuardVerdict::SuppressSilence;
    }
    if has_ngram_repetition_loop(trimmed) {
        return GuardVerdict::RetryHigherTemperature;
    }
    if compression_ratio(trimmed) > MAX_COMPRESSION_RATIO {
        return GuardVerdict::RetryHigherTemperature;
    }
    GuardVerdict::Accept
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppresses_silence_and_blacklist_only_when_no_speech_elevated() {
        assert_eq!(
            evaluate_guards("Thanks for watching!", 0.72, -1.2),
            GuardVerdict::SuppressSilence
        );
        assert_eq!(
            evaluate_guards("Thanks for watching!", 0.50, -0.3),
            GuardVerdict::SuppressSilence
        );
        // Genuine speech saying "Thanks for watching!" with low no_speech_prob must NOT be dropped.
        assert_eq!(
            evaluate_guards("Thanks for watching!", 0.05, -0.2),
            GuardVerdict::Accept
        );
    }

    #[test]
    fn detects_ngram_repetition_loop_and_high_compression_ratio() {
        let looped = "we need to go we need to go we need to go we need to go";
        assert!(has_ngram_repetition_loop(looped));
        assert_eq!(
            evaluate_guards(looped, 0.05, -0.3),
            GuardVerdict::RetryHigherTemperature
        );

        let repeated_chars = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        assert!(compression_ratio(repeated_chars) > MAX_COMPRESSION_RATIO);
        assert_eq!(
            evaluate_guards(repeated_chars, 0.05, -0.3),
            GuardVerdict::RetryHigherTemperature
        );
    }

    #[test]
    fn normal_speech_passes_cleanly() {
        let normal = "Today we are building a pure Rust speech recognition pipeline.";
        assert_eq!(evaluate_guards(normal, 0.08, -0.25), GuardVerdict::Accept);
    }
}
