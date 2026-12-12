//! Automated `<50ms` post-generation precision audit (`plan/07`, §3).

use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use qhs_subtitle::SubtitleCue;
use serde::{Deserialize, Serialize};
use unicode_normalization::is_nfc;

/// Summary of the post-generation precision audit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditReport {
    /// Whether all audit checks passed.
    pub audit_passed: bool,
    /// Number of generated files verified.
    pub checked_files: usize,
    /// Elapsed audit time in milliseconds.
    pub duration_ms: u64,
    /// Diagnostic errors (empty when `audit_passed` is `true`).
    pub errors: Vec<String>,
}

/// Runs the `<50ms` post-generation precision audit over generated files and cue tracks.
///
/// Checks:
/// 1. Every generated file exists and is non-empty.
/// 2. Every generated file is valid UTF-8 and NFC-normalized (ignoring optional leading BOM).
/// 3. Monotonic timestamps and non-negative durations on all cue tracks.
/// 4. Non-empty cue parity across target tracks when `master_cue_count > 0`.
pub fn run_post_gen_audit(
    output_files: &[PathBuf],
    cue_tracks: &[(String, Vec<SubtitleCue>)],
    expected_min_cues: usize,
) -> AuditReport {
    let start = Instant::now();
    let mut errors = Vec::new();
    let mut checked_files = 0usize;

    for path in output_files {
        checked_files += 1;
        match verify_file_utf8_nfc(path) {
            Ok(()) => {}
            Err(e) => errors.push(e),
        }
    }

    for (lang, cues) in cue_tracks {
        if expected_min_cues > 0 && cues.is_empty() {
            errors.push(format!("track `{lang}` produced 0 cues"));
        }
        let mut prev_start = 0u64;
        for (idx, cue) in cues.iter().enumerate() {
            if cue.end_ms <= cue.start_ms {
                errors.push(format!(
                    "track `{lang}` cue {idx} has non-positive duration ({}..{} ms)",
                    cue.start_ms, cue.end_ms
                ));
                break;
            }
            if idx > 0 && cue.start_ms < prev_start {
                errors.push(format!(
                    "track `{lang}` cue {idx} timestamp went backwards ({} < {prev_start})",
                    cue.start_ms
                ));
                break;
            }
            prev_start = cue.start_ms;

            for line in &cue.lines {
                if !is_nfc(line) {
                    errors.push(format!("track `{lang}` cue {idx} text is not UTF-8 NFC"));
                    break;
                }
            }
        }
    }

    let duration_ms = start.elapsed().as_millis() as u64;
    AuditReport {
        audit_passed: errors.is_empty(),
        checked_files,
        duration_ms,
        errors,
    }
}

fn verify_file_utf8_nfc(path: &Path) -> Result<(), String> {
    let bytes = fs::read(path)
        .map_err(|e| format!("cannot read generated file `{}`: {e}", path.display()))?;
    if bytes.is_empty() {
        return Err(format!("generated file `{}` is empty", path.display()));
    }
    let text = std::str::from_utf8(&bytes)
        .map_err(|e| format!("generated file `{}` is invalid UTF-8: {e}", path.display()))?;
    let body = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    if !is_nfc(body) {
        return Err(format!(
            "generated file `{}` is not UTF-8 NFC normalized",
            path.display()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audit_catches_non_monotonic_cues_and_passes_valid_cues() {
        let dir = std::env::temp_dir().join(format!("qhs-audit-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let srt = dir.join("test.srt");
        fs::write(&srt, "1\n00:00:00,000 --> 00:00:01,500\nHello world\n\n").unwrap();

        let valid_cues = vec![SubtitleCue {
            index: 1,
            start_ms: 0,
            end_ms: 1500,
            lines: vec!["Hello world".to_owned()],
            raw_text: "Hello world".to_owned(),
        }];
        let report = run_post_gen_audit(
            std::slice::from_ref(&srt),
            &[("eng_Latn".to_owned(), valid_cues)],
            1,
        );
        assert!(report.audit_passed, "{:?}", report.errors);

        let bad_cues = vec![
            SubtitleCue {
                index: 1,
                start_ms: 2000,
                end_ms: 3000,
                lines: vec!["A".to_owned()],
                raw_text: "A".to_owned(),
            },
            SubtitleCue {
                index: 2,
                start_ms: 1000,
                end_ms: 1500,
                lines: vec!["B".to_owned()],
                raw_text: "B".to_owned(),
            },
        ];
        let bad_report = run_post_gen_audit(&[srt], &[("eng_Latn".to_owned(), bad_cues)], 1);
        assert!(!bad_report.audit_passed);
        let _ = fs::remove_dir_all(&dir);
    }
}
