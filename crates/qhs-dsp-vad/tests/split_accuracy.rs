//! VAD split accuracy on synthesized speech in noise (`plan/05`, Phase 2
//! exit criterion; `plan/03`, section 2).
//!
//! The speech is real, from a text-to-speech synthesizer, and laid out with
//! known silences, so where every utterance starts and ends is known. Each
//! test states what the splitter must achieve in one listening condition.
//! What they do not promise is said in [`beat_like_noise_bridges_utterances_but_loses_none`].
//!
//! These tests need FFmpeg with its `flite` filter to build their fixtures,
//! and say so and stop if it is not there.

mod common;

use common::{Clip, Noise, Score, TempDir, Truth, assemble, clip, mix_noise, score, synthesize};
use qhs_dsp_vad::{VadConfig, plan_from_samples};

/// Sentences of varied length. None contains a `'`, a `:` or a `\`, which
/// would need escaping on the way to the synthesizer.
const SENTENCES: [&str; 12] = [
    "The quick brown fox jumps over the lazy dog.",
    "Pack my box with five dozen liquor jugs.",
    "Sphinx of black quartz, judge my vow.",
    "How vexingly quick daft zebras jump!",
    "The five boxing wizards jump quickly.",
    "Bright vixens jump; dozy fowl quack.",
    "Jackdaws love my big sphinx of quartz.",
    "Wow.",
    "Serve the hot crepes to the young children.",
    "Never jump over a fence that is too high for you.",
    "A tidy sum.",
    "She sells sea shells by the sea shore every Saturday morning.",
];

const VOICES: [&str; 3] = ["slt", "kal", "rms"];

/// The corpus: every sentence in every voice.
fn corpus(dir: &TempDir) -> Vec<Clip> {
    VOICES
        .iter()
        .flat_map(|voice| {
            SENTENCES
                .iter()
                .map(|text| clip(&synthesize(dir, text, voice), text))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// A conversation: ten turns whose silences are chosen to sit well clear of
/// the 400 ms the splitter merges across. Under it they must join, over it
/// they must stay apart.
///
/// Gaps: 0.15 join, 0.9 split, 0.25 join, 1.5 split, 0.6 split, 0.2 join,
/// 2.0 split, 0.1 join, 1.2 split. That is six runs of speech:
/// `{c0 c1} {c2 c3} {c4} {c5 c6} {c7 c8} {c9}`.
const TURNS_GAPS: [f64; 9] = [0.15, 0.9, 0.25, 1.5, 0.6, 0.2, 2.0, 0.1, 1.2];

fn turns(corpus: &[Clip], offset: usize) -> Vec<&Clip> {
    (0..10)
        .map(|k| &corpus[(offset + k * 3) % corpus.len()])
        .collect()
}

/// A conversation in known noise.
struct Fixture {
    samples: Vec<f32>,
    truth: Vec<Truth>,
}

fn conversation(corpus: &[Clip], offset: usize, noise: Noise, snr_db: f64) -> Fixture {
    let clips = turns(corpus, offset);
    let (mut samples, placements) = assemble(&clips, &TURNS_GAPS);
    let truth = Truth::from(&placements, &TURNS_GAPS);
    assert_eq!(truth.len(), 6);
    mix_noise(&mut samples, &placements, noise, snr_db);
    Fixture { samples, truth }
}

fn measure(label: &str, fixture: &Fixture) -> Score {
    let config = VadConfig::default();
    let segments = plan_from_samples(&fixture.samples, &config);
    score(
        label,
        &segments,
        &fixture.truth,
        config.pre_pad_ms as f64,
        config.post_pad_ms as f64,
    )
}

/// The most each kind of error may cost in one conversation.
#[derive(Clone, Copy, Debug)]
struct Limits {
    missed: usize,
    speech_lost_ms: f64,
    gap_taken_ms: f64,
    spurious: usize,
    fragments: usize,
    bridges: usize,
    onset_ms: f64,
    early_end_ms: f64,
    late_end_ms: f64,
}

impl Limits {
    /// Nothing wrong at all.
    const EXACT: Self = Self {
        missed: 0,
        speech_lost_ms: 0.0,
        gap_taken_ms: 0.0,
        spurious: 0,
        fragments: 0,
        bridges: 0,
        onset_ms: 0.0,
        early_end_ms: 0.0,
        late_end_ms: 0.0,
    };

    /// The same, with the edges allowed out by the given distances. An
    /// onset may be late by `onset_ms`; an end may be early by
    /// `early_end_ms` or late by `late_end_ms`.
    const fn edges(self, onset_ms: f64, early_end_ms: f64, late_end_ms: f64) -> Self {
        Self {
            onset_ms,
            early_end_ms,
            late_end_ms,
            ..self
        }
    }

    /// The same, allowing that much real speech to fall outside every
    /// segment, that much silence to be taken for speech, and that many
    /// utterances to be cut at a short pause.
    const fn allowing(self, speech_lost_ms: f64, gap_taken_ms: f64, fragments: usize) -> Self {
        Self {
            speech_lost_ms,
            gap_taken_ms,
            fragments,
            ..self
        }
    }

    #[track_caller]
    fn check(self, score: &Score) {
        let row = score.row();
        assert!(
            score.missed <= self.missed,
            "{row}\n  utterances missed: at most {}",
            self.missed
        );
        assert!(
            score.speech_lost_ms <= self.speech_lost_ms,
            "{row}\n  speech lost: at most {} ms",
            self.speech_lost_ms
        );
        assert!(
            score.gap_taken_ms <= self.gap_taken_ms,
            "{row}\n  silence taken for speech: at most {} ms",
            self.gap_taken_ms
        );
        assert!(
            score.spurious <= self.spurious,
            "{row}\n  segments of nothing but noise: at most {}",
            self.spurious
        );
        assert!(
            score.fragments <= self.fragments,
            "{row}\n  utterances cut at a short pause: at most {}",
            self.fragments
        );
        assert!(
            score.bridges <= self.bridges,
            "{row}\n  utterances bridged across a silence: at most {}",
            self.bridges
        );
        assert!(
            score.worst_onset_ms() <= self.onset_ms,
            "{row}\n  an onset is {} ms out: at most {}",
            score.worst_onset_ms(),
            self.onset_ms
        );
        assert!(
            score.worst_early_end_ms() <= self.early_end_ms,
            "{row}\n  an end is {} ms early: at most {}",
            score.worst_early_end_ms(),
            self.early_end_ms
        );
        assert!(
            score.worst_late_end_ms() <= self.late_end_ms,
            "{row}\n  an end is {} ms late: at most {}",
            score.worst_late_end_ms(),
            self.late_end_ms
        );
    }
}

/// Builds the corpus, or says why it cannot and stops the test.
fn with_speech(test: &str, body: impl FnOnce(&[Clip])) {
    assert!(
        common::speech_synthesizer(),
        "{test} needs ffmpeg with its flite filter to build its fixtures"
    );
    let dir = TempDir::new("accuracy");
    let corpus = corpus(&dir);
    for piece in &corpus {
        assert!(
            (300.0..8_000.0).contains(&piece.len_ms()),
            "`{}` is {} ms long",
            piece.text,
            piece.len_ms()
        );
    }
    body(&corpus);
}

/// Noise that keeps a steady level. The splitter's rules are relative to it,
/// and each of these defeats one of them on its own.
const STATIONARY: [Noise; 3] = [Noise::White, Noise::Pink, Noise::Tonal];

#[test]
fn clean_speech_is_split_exactly() {
    with_speech("clean_speech_is_split_exactly", |corpus| {
        for offset in 0..3 {
            let fixture = conversation(corpus, offset, Noise::None, 99.0);
            let score = measure("clean", &fixture);
            // A start is found to the hop. An end can be three hops late:
            // the hop after the last still has the word in its 25 ms
            // window, and the high-pass filter rings on for a hop or two.
            Limits::EXACT.edges(50.0, 50.0, 50.0).check(&score);
            assert_eq!(score.found, score.runs, "{}", score.row());
        }
    });
}

#[test]
fn speech_is_split_exactly_over_stationary_noise_30_db_down() {
    with_speech(
        "speech_is_split_exactly_over_stationary_noise_30_db_down",
        |corpus| {
            for noise in STATIONARY {
                for offset in 0..3 {
                    let fixture = conversation(corpus, offset, noise, 30.0);
                    let score = measure(noise.name(), &fixture);
                    // A word ending that fades out goes under the noise before
                    // it has quite gone; the 300 ms of padding still holds it.
                    Limits::EXACT.edges(100.0, 200.0, 50.0).check(&score);
                    assert_eq!(score.found, score.runs, "{}", score.row());
                }
            }
        },
    );
}

#[test]
fn no_utterance_is_lost_over_stationary_noise_20_db_down() {
    with_speech(
        "no_utterance_is_lost_over_stationary_noise_20_db_down",
        |corpus| {
            for noise in STATIONARY {
                for offset in 0..3 {
                    let fixture = conversation(corpus, offset, noise, 20.0);
                    let score = measure(noise.name(), &fixture);
                    // Both edges of a pause now read tens of milliseconds
                    // further in, so a 100 to 250 ms pause between two words
                    // can read as 400 ms: an utterance comes out in two. Both
                    // halves are transcribed, which costs nothing.
                    Limits::EXACT
                        .edges(150.0, 300.0, 100.0)
                        .allowing(150.0, 150.0, 3)
                        .check(&score);
                }
            }
        },
    );
}

#[test]
fn no_utterance_is_lost_over_stationary_noise_10_db_down() {
    with_speech(
        "no_utterance_is_lost_over_stationary_noise_10_db_down",
        |corpus| {
            for noise in STATIONARY {
                for offset in 0..3 {
                    let fixture = conversation(corpus, offset, noise, 10.0);
                    let score = measure(noise.name(), &fixture);
                    // A soft first or last syllable now goes under the noise
                    // for good: a few hundred milliseconds of an hour's speech
                    // in all. Every utterance is still found, with its onset a
                    // quarter of a second late at worst, and no noise is taken
                    // for speech.
                    Limits::EXACT
                        .edges(250.0, 300.0, 150.0)
                        .allowing(400.0, 150.0, usize::MAX)
                        .check(&score);
                }
            }
        },
    );
}

#[test]
fn beat_like_noise_bridges_utterances_but_loses_none() {
    with_speech(
        "beat_like_noise_bridges_utterances_but_loses_none",
        |corpus| {
            // This is the splitter's known limit. Music that rises and falls
            // the way speech does cannot be told from speech by energy and
            // spectral shape, however far below the speech it is. The splitter
            // then errs towards including it: neighbouring utterances come out
            // as one segment, and some stretches of it as segments of their own.
            // What it must still do is find every utterance and lose none of
            // it. The decoder's own silence guard is the next line of defence.
            for snr in [40.0, 30.0, 20.0] {
                for offset in 0..3 {
                    let fixture = conversation(corpus, offset, Noise::Music, snr);
                    let score = measure("music", &fixture);
                    assert_eq!(score.missed, 0, "{} dB down: {}", snr as u32, score.row());
                    assert_eq!(
                        score.speech_lost_ms,
                        0.0,
                        "{} dB down: {}",
                        snr as u32,
                        score.row()
                    );
                    eprintln!("music {} dB down: {}", snr as u32, score.row());
                }
            }
        },
    );
}

#[test]
fn a_long_conversation_is_cut_in_pauses_and_loses_nothing() {
    with_speech(
        "a_long_conversation_is_cut_in_pauses_and_loses_nothing",
        |corpus| {
            // 40 sentences 150 ms apart, over pink noise 30 dB down: one run of
            // speech, far past the 28 s a segment may last.
            let clips: Vec<&Clip> = (0..40).map(|k| &corpus[(k * 5) % corpus.len()]).collect();
            let gaps = [0.15; 39];
            let (mut samples, placements) = assemble(&clips, &gaps);
            let truth = Truth::from(&placements, &gaps);
            assert_eq!(truth.len(), 1, "one run of speech");
            mix_noise(&mut samples, &placements, Noise::Pink, 30.0);
            let config = VadConfig::default();
            let segments = plan_from_samples(&samples, &config);
            let score = score("long", &segments, &truth, 200.0, 300.0);

            let run_ms = truth[0].end_ms - truth[0].start_ms;
            assert!(run_ms > 80_000.0, "the run is {run_ms} ms long");
            let least_pieces = (run_ms / config.max_chunk_ms as f64).ceil() as usize;
            assert!(
                segments.len() >= least_pieces,
                "{} segments for a {run_ms} ms run",
                segments.len()
            );
            for segment in &segments {
                assert!(
                    segment.end_ms - segment.start_ms <= config.max_chunk_ms,
                    "segment {} is {} ms long",
                    segment.id,
                    segment.end_ms - segment.start_ms
                );
            }
            Limits::EXACT
                .edges(150.0, 300.0, 300.0)
                .allowing(150.0, 150.0, usize::MAX)
                .check(&score);

            // Every cut lies in one of the 150 ms silences between sentences:
            // a cut anywhere else is a cut inside a word.
            let pauses: Vec<(f64, f64)> = placements
                .windows(2)
                .map(|pair| {
                    let end =
                        (pair[0].start + pair[0].clip.samples.len()) as f64 * 1000.0 / 16_000.0;
                    (end, pair[1].start as f64 * 1000.0 / 16_000.0)
                })
                .collect();
            for pair in segments.windows(2) {
                let cut = pair[0].end_ms;
                assert_eq!(cut, pair[1].start_ms, "a hole or an overlap at {cut} ms");
                let in_a_pause = pauses
                    .iter()
                    .any(|&(from, to)| cut as f64 >= from && cut as f64 <= to);
                assert!(in_a_pause, "cut at {cut} ms is inside a sentence");
            }
        },
    );
}

// The whole table, for the record. Run with
// `cargo test -p qhs-dsp-vad --test split_accuracy report -- --ignored --nocapture`.
#[test]
#[ignore = "reports the VAD accuracy table"]
fn report_split_accuracy() {
    with_speech("report_split_accuracy", |corpus| {
        let conditions = [
            (Noise::None, 99.0),
            (Noise::White, 30.0),
            (Noise::Pink, 30.0),
            (Noise::Tonal, 30.0),
            (Noise::White, 20.0),
            (Noise::Pink, 20.0),
            (Noise::Tonal, 20.0),
            (Noise::White, 10.0),
            (Noise::Pink, 10.0),
            (Noise::Tonal, 10.0),
            (Noise::Music, 40.0),
            (Noise::Music, 30.0),
            (Noise::Music, 20.0),
        ];
        println!("three conversations, 18 utterances, in each condition");
        for (noise, snr) in conditions {
            let mut total: Option<Score> = None;
            for offset in 0..3 {
                let fixture = conversation(corpus, offset, noise, snr);
                let one = measure(noise.name(), &fixture);
                match total.as_mut() {
                    None => total = Some(one),
                    Some(sum) => sum.absorb(&one),
                }
            }
            let mut sum = total.expect("three conversations");
            sum.label = format!("{} {} dB", noise.name(), snr as u32);
            println!("{}", sum.row());
        }
    });
}
