//! Unicode normalization, grapheme-safe wrapping and BiDi isolation.
//!
//! Implements `plan/04_TRANSLATION_AND_SUBTITLE_SPEC.md` (section 2):
//! - UTF-8 NFC normalization and BOM stripping for internal cue text.
//! - Extended grapheme-cluster wrapping so Indic/Bengali conjuncts never
//!   split mid-cluster, and CJK/fullwidth characters count as 2 display cols.
//! - Spaceless UAX #29 wrapping strictly for spaceless scripts
//!   (`Hans`, `Hant`, `Jpan`, `Thai`, `Laoo`, `Khmr`, `Mymr`).
//! - RTL-only BiDi isolates (`RLI`/`PDI` `\u{2067}..\u{2069}` and `LRI`/`PDI`
//!   `\u{2066}..\u{2069}` for embedded LTR tokens like numbers and URLs).

use qhs_core::Script;
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

/// Left-to-Right Isolate (`LRI`).
pub const LRI: char = '\u{2066}';
/// Right-to-Left Isolate (`RLI`).
pub const RLI: char = '\u{2067}';
/// Pop Directional Isolate (`PDI`).
pub const PDI: char = '\u{2069}';
/// UTF-8 Byte Order Mark (`BOM`), stripped from internal blocks and added
/// only to standalone `.srt` files when `--bom` is explicitly requested.
pub const UTF8_BOM: char = '\u{FEFF}';

/// Normalizes subtitle text to UTF-8 NFC, strips any embedded BOM, and
/// collapses redundant whitespace runs into single ASCII spaces.
#[must_use]
pub fn normalize_nfc(text: &str) -> String {
    let nfc: String = text.chars().filter(|&c| c != UTF8_BOM).nfc().collect();
    let mut out = String::with_capacity(nfc.len());
    for word in nfc.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

/// Returns the terminal/subtitle display column width of `text`.
///
/// CJK/fullwidth glyphs count as `2` columns; combining marks count as `0`.
#[must_use]
pub fn display_width(text: &str) -> usize {
    UnicodeWidthStr::width(text)
}

/// Returns `true` when `script` (or script auto-detection if `None`) uses
/// spaceless word layout (`CJK`, `Japanese`, `Thai`, `Lao`, `Khmer`, `Myanmar`).
#[must_use]
pub fn is_spaceless_script(script: Option<Script>, text: &str) -> bool {
    if let Some(s) = script {
        return matches!(
            s,
            Script::Hans
                | Script::Hant
                | Script::Jpan
                | Script::Thai
                | Script::Laoo
                | Script::Khmr
                | Script::Mymr
        );
    }
    text.chars().any(is_spaceless_char)
}

fn is_spaceless_char(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x3040..=0x30FF // Hiragana & Katakana
        | 0x3400..=0x4DBF // CJK Extension A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        | 0x0E00..=0x0E7F // Thai
        | 0x0E80..=0x0EFF // Lao
        | 0x1780..=0x17FF // Khmer
        | 0x1000..=0x109F // Myanmar
    )
}

fn is_no_line_start_punct(g: &str) -> bool {
    matches!(
        g,
        "。" | "、"
            | "，"
            | "．"
            | "！"
            | "？"
            | "："
            | "；"
            | "」"
            | "』"
            | "）"
            | "】"
            | "》"
            | "〉"
            | "."
            | ","
            | "!"
            | "?"
            | ":"
            | ";"
            | ")"
            | "]"
    )
}

/// Wraps `text` into at most `max_lines` lines, each targeting `<= max_cols`
/// display columns, respecting grapheme clusters and script rules.
#[must_use]
pub fn wrap_lines(
    text: &str,
    max_cols: usize,
    max_lines: usize,
    script: Option<Script>,
) -> Vec<String> {
    let clean = normalize_nfc(text);
    if clean.is_empty() || max_cols == 0 || max_lines == 0 {
        return Vec::new();
    }
    if display_width(&clean) <= max_cols || max_lines == 1 {
        if max_lines == 1 && display_width(&clean) > max_cols {
            return vec![truncate_graphemes(&clean, max_cols)];
        }
        return vec![clean];
    }

    if is_spaceless_script(script, &clean) {
        wrap_spaceless(&clean, max_cols, max_lines)
    } else {
        wrap_spaced(&clean, max_cols, max_lines)
    }
}

fn truncate_graphemes(text: &str, max_cols: usize) -> String {
    let mut out = String::new();
    let mut cols = 0usize;
    for g in text.graphemes(true) {
        let w = display_width(g);
        if cols + w > max_cols && !out.is_empty() {
            break;
        }
        out.push_str(g);
        cols += w;
    }
    out
}

fn wrap_spaced(clean: &str, max_cols: usize, max_lines: usize) -> Vec<String> {
    let words: Vec<&str> = clean.split(' ').filter(|w| !w.is_empty()).collect();
    if words.is_empty() {
        return Vec::new();
    }

    // For 2-line cues that fit within 2 * max_cols, choose a balanced split
    // (preferring a bottom-heavy pyramid on ties).
    if max_lines == 2 && words.len() >= 2 {
        let mut best_split: Option<(usize, usize, usize)> = None; // (max_w, line1_w, split_idx)
        for split in 1..words.len() {
            let l1 = words[..split].join(" ");
            let l2 = words[split..].join(" ");
            let w1 = display_width(&l1);
            let w2 = display_width(&l2);
            if w1 <= max_cols && w2 <= max_cols {
                let score = (w1.max(w2), w1);
                if best_split.is_none_or(|b| score < (b.0, b.1)) {
                    best_split = Some((score.0, score.1, split));
                }
            }
        }
        if let Some((_, _, split)) = best_split {
            return vec![words[..split].join(" "), words[split..].join(" ")];
        }
    }

    // Greedy word packing with grapheme-safe fallback for over-long single words.
    let mut lines: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut current_cols = 0usize;

    for word in words {
        let w_cols = display_width(word);
        let needed = if current.is_empty() {
            w_cols
        } else {
            current_cols + 1 + w_cols
        };
        if needed <= max_cols {
            if !current.is_empty() {
                current.push(' ');
                current_cols += 1;
            }
            current.push_str(word);
            current_cols += w_cols;
        } else if w_cols <= max_cols {
            if !current.is_empty() {
                lines.push(std::mem::take(&mut current));
            }
            current.push_str(word);
            current_cols = w_cols;
        } else {
            // Single word exceeds max_cols: split strictly on grapheme boundaries.
            if !current.is_empty() {
                lines.push(std::mem::take(&mut current));
                current_cols = 0;
            }
            for g in word.graphemes(true) {
                let gw = display_width(g);
                if current_cols + gw > max_cols && !current.is_empty() {
                    lines.push(std::mem::take(&mut current));
                    current_cols = 0;
                }
                current.push_str(g);
                current_cols += gw;
            }
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }

    collapse_to_max_lines(lines, max_lines, " ")
}

fn wrap_spaceless(clean: &str, max_cols: usize, max_lines: usize) -> Vec<String> {
    let clusters: Vec<&str> = clean.graphemes(true).collect();
    if clusters.is_empty() {
        return Vec::new();
    }
    let total_cols: usize = clusters.iter().map(|g| display_width(g)).sum();
    let target_cols = if max_lines == 2 && total_cols > max_cols && total_cols <= max_cols * 2 {
        total_cols.div_ceil(2).min(max_cols)
    } else {
        max_cols
    };

    let mut lines: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut current_cols = 0usize;

    for (idx, &g) in clusters.iter().enumerate() {
        let gw = display_width(g);
        let next_is_no_start = clusters
            .get(idx + 1)
            .is_some_and(|next| is_no_line_start_punct(next));

        if current_cols + gw > target_cols && !current.is_empty() && !is_no_line_start_punct(g) {
            lines.push(std::mem::take(&mut current));
            current_cols = 0;
        }
        current.push_str(g);
        current_cols += gw;

        // If the next cluster is closing punctuation and we are right at the limit,
        // keep going so punctuation stays attached to this line if it fits max_cols.
        if next_is_no_start && current_cols >= target_cols && current_cols < max_cols {
            continue;
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }

    collapse_to_max_lines(lines, max_lines, "")
}

fn collapse_to_max_lines(mut lines: Vec<String>, max_lines: usize, sep: &str) -> Vec<String> {
    if lines.len() <= max_lines {
        return lines;
    }
    let head = lines.drain(..max_lines - 1).collect::<Vec<_>>();
    let tail = lines.join(sep);
    let mut out = head;
    out.push(tail);
    out
}

/// Applies Unicode BiDi isolation (`RLI`..`PDI`) strictly for RTL-dominant
/// scripts (`Arab`, `Hebr`), wrapping embedded LTR tokens (`URLs`, numbers,
/// Latin words) in `LRI`..`PDI`.
///
/// Leaves LTR tracks untouched (never applies blanket RTL isolates to LTR).
#[must_use]
pub fn apply_bidi_safety(line: &str, script: Option<Script>) -> String {
    if !script.is_some_and(Script::is_right_to_left) {
        return line.to_owned();
    }
    if line.is_empty() {
        return String::new();
    }

    // Wrap contiguous LTR runs (ASCII letters/digits, URLs) in LRI..PDI.
    let mut inner = String::with_capacity(line.len() + 8);
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if is_ltr_token_start(c) {
            let mut token = String::new();
            token.push(c);
            while let Some(&next) = chars.peek() {
                if is_ltr_token_cont(next) {
                    token.push(next);
                    chars.next();
                } else {
                    break;
                }
            }
            // Trim trailing punctuation that belongs to the RTL sentence.
            let mut trailing = String::new();
            while let Some(last) = token.chars().last() {
                if matches!(last, '.' | ',' | ':' | ';' | ')' | ']' | '!' | '?') {
                    token.pop();
                    trailing.insert(0, last);
                } else {
                    break;
                }
            }
            if !token.is_empty() {
                inner.push(LRI);
                inner.push_str(&token);
                inner.push(PDI);
            }
            inner.push_str(&trailing);
        } else {
            inner.push(c);
        }
    }

    format!("{RLI}{inner}{PDI}")
}

fn is_ltr_token_start(c: char) -> bool {
    c.is_ascii_alphanumeric()
}

fn is_ltr_token_cont(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || matches!(
            c,
            '.' | ',' | ':' | '/' | '-' | '_' | '%' | '+' | '?' | '=' | '&' | '#' | '@'
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nfc_normalizes_decomposed_bengali_and_strips_bom() {
        // Decomposed NFD-like BOM + text
        let input = "\u{FEFF}  hello   world  ";
        assert_eq!(normalize_nfc(input), "hello world");

        // Decomposed Unicode e + combining acute -> NFC é
        let decomposed = "caf\u{0065}\u{0301}";
        let normalized = normalize_nfc(decomposed);
        assert_eq!(normalized, "caf\u{00e9}");
        assert_eq!(normalized.chars().count(), 4);
    }

    #[test]
    fn bengali_conjuncts_never_split_mid_cluster() {
        // Long single token made of Bengali conjuncts "ক্ষ" repeated 25 times.
        let token = "ক্ষ".repeat(25);
        let lines = wrap_lines(&token, 20, 4, Some(Script::Beng));
        assert!(lines.len() >= 2);
        for line in &lines {
            // Every line must be an exact multiple of "ক্ষ", never split at virama `\u{09CD}`.
            assert!(!line.starts_with('\u{09CD}'));
            assert!(!line.ends_with('\u{09CD}'));
            assert_eq!(line.matches("ক্ষ").count() * "ক্ষ".len(), line.len());
        }
    }

    #[test]
    fn cjk_wraps_on_spaceless_2x_display_columns() {
        // 24 CJK chars = 48 display columns -> wraps cleanly into 2 lines <= 42 cols each.
        let zh = "这是一个用于测试中文字幕自动换行的标准示例句子";
        let lines = wrap_lines(zh, 42, 2, Some(Script::Hans));
        assert_eq!(lines.len(), 2);
        assert!(display_width(&lines[0]) <= 42);
        assert!(display_width(&lines[1]) <= 42);
        assert_eq!(lines.concat(), zh);
    }

    #[test]
    fn bidi_wraps_rtl_only_and_isolates_embedded_ltr_tokens() {
        let ar = "مرحبا بكم في QiraHub 2026 اليوم";
        let bidi = apply_bidi_safety(ar, Some(Script::Arab));
        assert!(bidi.starts_with(RLI));
        assert!(bidi.ends_with(PDI));
        assert!(bidi.contains(&format!("{LRI}QiraHub{PDI}")));
        assert!(bidi.contains(&format!("{LRI}2026{PDI}")));

        // LTR must never get RTL isolates.
        let en = "Hello QiraHub 2026";
        assert_eq!(apply_bidi_safety(en, Some(Script::Latn)), en);
    }
}
