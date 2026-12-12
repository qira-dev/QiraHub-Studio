//! Cross-attention Dynamic Time Warping (DTW) word timestamp aligner (`plan/03`, §3).

use qhs_core::contracts::WordSpan;

/// Each Whisper encoder frame after Conv1D stride-2 corresponds to `20 ms`.
pub const ENCODER_FRAME_MS: u64 = 20;
/// Maximum Whisper encoder frames in a 30s chunk (`30_000 / 20 = 1500`).
pub const MAX_ENCODER_FRAMES: usize = 1_500;

/// One decoded text token paired with its cross-attention row and probability.
#[derive(Debug, Clone)]
pub struct TokenAttention {
    /// Decoded UTF-8 piece for this token (may start with leading space `' '` for new word).
    pub piece: String,
    /// Softmax probability of the chosen token (`0.0..=1.0`).
    pub prob: f32,
    /// Mean normalized cross-attention across alignment heads over `[0..n_enc_frames]`.
    pub attn: Vec<f32>,
}

/// Aligns tokens monotonically to `20 ms` encoder frames using DTW, clamping strictly
/// to `chunk_duration_ms` (never the zero-padded `30s` tail), and groups tokens into [`WordSpan`]s.
#[must_use]
pub fn align_words_dtw(
    tokens: &[TokenAttention],
    segment_start_ms: u64,
    chunk_duration_ms: u64,
) -> Vec<WordSpan> {
    if tokens.is_empty() || chunk_duration_ms == 0 {
        return Vec::new();
    }

    let n_frames =
        ((chunk_duration_ms.div_ceil(ENCODER_FRAME_MS)) as usize).clamp(1, MAX_ENCODER_FRAMES);
    let n_tok = tokens.len();

    // Build cost matrix: C[i][j] = -log_attn(token i, frame j) with gentle smoothing.
    let mut cost = vec![vec![10.0f32; n_frames]; n_tok];
    for (i, tok) in tokens.iter().enumerate() {
        let len = tok.attn.len().min(n_frames);
        let sum: f32 = tok.attn[..len].iter().copied().sum();
        let inv = if sum > 1e-9 { 1.0 / sum } else { 0.0 };
        for j in 0..n_frames {
            let p = if j < len && inv > 0.0 {
                (tok.attn[j] * inv).max(1e-6)
            } else {
                1.0 / n_frames as f32
            };
            cost[i][j] = -p.ln();
        }
    }

    // Standard monotonic DTW DP: dp[i][j] = cost[i][j] + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
    let mut dp = vec![vec![f32::INFINITY; n_frames]; n_tok];
    let mut back = vec![vec![0u8; n_frames]; n_tok]; // 0=diag, 1=up(i-1), 2=left(j-1)

    dp[0][0] = cost[0][0];
    for j in 1..n_frames {
        dp[0][j] = dp[0][j - 1] + cost[0][j];
        back[0][j] = 2;
    }
    for i in 1..n_tok {
        dp[i][0] = dp[i - 1][0] + cost[i][0];
        back[i][0] = 1;
    }
    for i in 1..n_tok {
        for j in 1..n_frames {
            let d_diag = dp[i - 1][j - 1];
            let d_up = dp[i - 1][j];
            let d_left = dp[i][j - 1];
            let (best, dir) = if d_diag <= d_up && d_diag <= d_left {
                (d_diag, 0u8)
            } else if d_up <= d_left {
                (d_up, 1u8)
            } else {
                (d_left, 2u8)
            };
            dp[i][j] = cost[i][j] + best;
            back[i][j] = dir;
        }
    }

    // Backtrack from (n_tok - 1, n_frames - 1)
    let mut tok_min_f = vec![usize::MAX; n_tok];
    let mut tok_max_f = vec![0usize; n_tok];
    let mut i = n_tok - 1;
    let mut j = n_frames - 1;
    loop {
        tok_min_f[i] = tok_min_f[i].min(j);
        tok_max_f[i] = tok_max_f[i].max(j);
        if i == 0 && j == 0 {
            break;
        }
        match back[i][j] {
            0 => {
                i = i.saturating_sub(1);
                j = j.saturating_sub(1);
            }
            1 => {
                i = i.saturating_sub(1);
            }
            _ => {
                j = j.saturating_sub(1);
            }
        }
    }

    // Group subword tokens into WordSpans on whitespace boundaries.
    let mut words: Vec<WordSpan> = Vec::new();
    let mut cur_word = String::new();
    let mut cur_start_f = 0usize;
    let mut cur_end_f = 0usize;
    let mut cur_prob_sum = 0.0f32;
    let mut cur_count = 0usize;

    for (idx, tok) in tokens.iter().enumerate() {
        let starts_new = tok.piece.starts_with(char::is_whitespace) && !cur_word.is_empty();
        if starts_new {
            push_word(
                &mut words,
                &cur_word,
                cur_start_f,
                cur_end_f,
                cur_prob_sum / cur_count.max(1) as f32,
                segment_start_ms,
                chunk_duration_ms,
            );
            cur_word.clear();
            cur_prob_sum = 0.0;
            cur_count = 0;
        }

        let trimmed = tok.piece.trim();
        if !trimmed.is_empty() {
            if cur_count == 0 {
                cur_start_f = tok_min_f[idx];
            } else {
                cur_start_f = cur_start_f.min(tok_min_f[idx]);
            }
            cur_end_f = cur_end_f.max(tok_max_f[idx] + 1);
            cur_word.push_str(trimmed);
            cur_prob_sum += tok.prob.clamp(0.0, 1.0);
            cur_count += 1;
        }
    }

    if !cur_word.is_empty() {
        push_word(
            &mut words,
            &cur_word,
            cur_start_f,
            cur_end_f,
            cur_prob_sum / cur_count.max(1) as f32,
            segment_start_ms,
            chunk_duration_ms,
        );
    }

    // Enforce monotonic non-decreasing word boundaries.
    let max_end_ms = segment_start_ms.saturating_add(chunk_duration_ms);
    let mut prev_end = segment_start_ms;
    for w in &mut words {
        w.start_ms = w.start_ms.max(prev_end).min(max_end_ms);
        w.end_ms = w.end_ms.max(w.start_ms).min(max_end_ms);
        prev_end = w.end_ms;
    }
    words
}

fn push_word(
    out: &mut Vec<WordSpan>,
    word: &str,
    start_f: usize,
    end_f: usize,
    prob: f32,
    segment_start_ms: u64,
    chunk_duration_ms: u64,
) {
    let rel_start = (start_f as u64 * ENCODER_FRAME_MS).min(chunk_duration_ms);
    let rel_end = ((end_f as u64) * ENCODER_FRAME_MS)
        .max(rel_start + ENCODER_FRAME_MS)
        .min(chunk_duration_ms);
    out.push(WordSpan {
        word: word.to_owned(),
        start_ms: segment_start_ms.saturating_add(rel_start),
        end_ms: segment_start_ms.saturating_add(rel_end),
        prob,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtw_clamps_strictly_to_chunk_duration_and_stays_monotonic() {
        // 2-second chunk (100 encoder frames), even if attention vectors have 1500 entries.
        let mut a1 = vec![0.01f32; 1500];
        a1[10] = 0.9;
        let mut a2 = vec![0.01f32; 1500];
        a2[40] = 0.9;
        let mut a3 = vec![0.01f32; 1500];
        a3[80] = 0.9;

        let tokens = vec![
            TokenAttention {
                piece: "Hello".to_owned(),
                prob: 0.95,
                attn: a1,
            },
            TokenAttention {
                piece: " world".to_owned(),
                prob: 0.92,
                attn: a2,
            },
            TokenAttention {
                piece: "!".to_owned(),
                prob: 0.88,
                attn: a3,
            },
        ];

        let words = align_words_dtw(&tokens, 10_000, 2_000);
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].word, "Hello");
        assert_eq!(words[1].word, "world!");
        assert!(words[0].start_ms >= 10_000);
        assert!(words[0].end_ms <= words[1].start_ms);
        assert!(words[1].end_ms <= 12_000);
    }
}
