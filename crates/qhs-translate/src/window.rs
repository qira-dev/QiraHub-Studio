//! 3–5 Line Sliding Context Window & `[L0..Lk]` Alignment Recovery (`plan/04`, §1).

use qhs_core::NllbLangCode;

use crate::error::Result;
use crate::model::NllbModel;

/// Core batch size (4 lines) + up to 1 context line on each side (`3–5` lines total).
pub const WINDOW_CORE_LINES: usize = 4;

/// Backend trait for translating tagged or single strings (implemented by [`NllbModel`] and tests).
pub trait TextTranslator: Sync {
    /// Translates `input` from `src` to `tgt`.
    fn translate(&self, input: &str, src: NllbLangCode, tgt: NllbLangCode) -> Result<String>;
}

impl TextTranslator for NllbModel {
    fn translate(&self, input: &str, src: NllbLangCode, tgt: NllbLangCode) -> Result<String> {
        NllbModel::translate(self, input, src, tgt)
    }
}

/// Formats `lines` with explicit `[L0] ...` markers for batch translation.
#[must_use]
pub fn format_marked_batch(lines: &[&str]) -> String {
    let mut out = String::new();
    for (i, line) in lines.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(&format!("[L{i}] {line}"));
    }
    out
}

/// Parses `[L0..Lk]` markers back into `expected_len` ordered strings.
///
/// Returns `None` if ANY marker `[L0]..[L{expected_len-1}]` is missing, duplicated,
/// or out of order—triggering 1-by-1 isolated fallback recovery so timestamps NEVER shift.
#[must_use]
pub fn parse_marked_batch(decoded: &str, expected_len: usize) -> Option<Vec<String>> {
    if expected_len == 0 {
        return Some(Vec::new());
    }
    let mut positions = Vec::with_capacity(expected_len);
    let mut search_from = 0usize;
    for i in 0..expected_len {
        let tag = format!("[L{i}]");
        if decoded.matches(&tag).count() != 1 {
            return None;
        }
        let rel = decoded[search_from..].find(&tag)?;
        let abs = search_from + rel;
        positions.push((abs, tag.len()));
        search_from = abs + tag.len();
    }
    // Reject extra trailing markers such as `[L{expected_len}]`.
    if decoded.contains(&format!("[L{expected_len}]")) {
        return None;
    }

    let mut out = Vec::with_capacity(expected_len);
    for i in 0..expected_len {
        let content_start = positions[i].0 + positions[i].1;
        let content_end = if i + 1 < expected_len {
            positions[i + 1].0
        } else {
            decoded.len()
        };
        let slice = decoded[content_start..content_end].trim();
        out.push(slice.to_owned());
    }
    Some(out)
}

/// Translates `segments` (with optional `prev_context` and `next_context`) in a marked
/// sliding window, falling back 1-by-1 on any marker-alignment mismatch.
pub fn translate_window_with_fallback<T: TextTranslator>(
    translator: &T,
    core_lines: &[&str],
    prev_context: Option<&str>,
    next_context: Option<&str>,
    src: NllbLangCode,
    tgt: NllbLangCode,
) -> Result<Vec<String>> {
    if core_lines.is_empty() {
        return Ok(Vec::new());
    }

    let mut window: Vec<&str> = Vec::with_capacity(core_lines.len() + 2);
    let has_prev = prev_context.is_some();
    if let Some(p) = prev_context {
        window.push(p);
    }
    let core_start = window.len();
    window.extend_from_slice(core_lines);
    let core_end = window.len();
    if let Some(n) = next_context {
        window.push(n);
    }

    let prompt = format_marked_batch(&window);
    let raw = translator.translate(&prompt, src, tgt)?;
    if let Some(parsed) = parse_marked_batch(&raw, window.len()) {
        let _ = has_prev;
        return Ok(parsed[core_start..core_end].to_vec());
    }

    // Marker drop or merge detected: recover each core line 1-by-1 in isolated fallback mode.
    let mut recovered = Vec::with_capacity(core_lines.len());
    for &line in core_lines {
        let single = translator.translate(line, src, tgt)?;
        recovered.push(single.trim().to_owned());
    }
    Ok(recovered)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FlakyBatchTranslator;
    impl TextTranslator for FlakyBatchTranslator {
        fn translate(&self, input: &str, _src: NllbLangCode, _tgt: NllbLangCode) -> Result<String> {
            // Drop [L2] deliberately when batch-marked to force 1-by-1 fallback recovery!
            if input.contains("[L0]") {
                Ok("[L0] ctx\n[L1] এক\nদুই".to_owned())
            } else {
                Ok(format!("tr:{input}"))
            }
        }
    }

    #[test]
    fn recovers_1_by_1_when_batch_drops_marker() {
        let src: NllbLangCode = "eng_Latn".parse().unwrap();
        let tgt: NllbLangCode = "ben_Beng".parse().unwrap();
        let out = translate_window_with_fallback(
            &FlakyBatchTranslator,
            &["one", "two"],
            Some("prev"),
            None,
            src,
            tgt,
        )
        .unwrap();
        assert_eq!(out, vec!["tr:one", "tr:two"]);
    }

    #[test]
    fn parses_valid_marked_batch_preserving_exact_count() {
        let parsed = parse_marked_batch("[L0] A\n[L1] B\n[L2] C", 3).unwrap();
        assert_eq!(parsed, vec!["A", "B", "C"]);
        assert!(parse_marked_batch("[L0] A\n[L2] C", 3).is_none());
        // Duplicate [L0] or [L1], or extra [L3], must be rejected.
        assert!(parse_marked_batch("[L0] A\n[L0] B\n[L1] C", 2).is_none());
        assert!(parse_marked_batch("[L0] A\n[L1] B\n[L1] C", 2).is_none());
        assert!(parse_marked_batch("[L0] A\n[L1] B\n[L2] C", 2).is_none());
    }
}
