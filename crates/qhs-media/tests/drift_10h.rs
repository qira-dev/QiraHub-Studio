//! Batch 5 gate: `< 0.1 ms` cumulative audio/video drift over a 10-hour VFR timeline.

use qhs_core::time::RationalTime;
use qhs_media::RationalTimeline;

#[test]
fn vfr_10_hour_timeline_stays_within_sub_tenth_millisecond_drift() {
    // 10 hours = 36,000 seconds @ 90 kHz MPEG-TS / BMFF timebase.
    const TEN_HOURS_SECS: u128 = 36_000;
    const TIMEBASE_DEN: u128 = 90_000;
    const SAMPLE_RATE: u32 = 48_000;

    // Anchor at non-zero AI/camera video PTS_0 (e.g. 1.25 s).
    const PTS0_TICKS: u128 = 112_500;
    let pts0 = RationalTime::new(PTS0_TICKS, TIMEBASE_DEN);
    let mut tl = RationalTimeline::new(pts0);

    // Simulate VFR packets (alternating 23.976 fps, 30 fps, 59.94 fps frame durations)
    // spanning 10 hours (3,240,000,000 ticks at 90 kHz).
    let target_ticks = TEN_HOURS_SECS * TIMEBASE_DEN;
    let vfr_steps = [3753u128, 3000, 1501, 3003, 1502, 3754];
    let mut elapsed_ticks = 0u128;
    let mut idx = 0usize;
    let start_sample = RationalTimeline::sample_index_at(pts0, SAMPLE_RATE);

    while elapsed_ticks < target_ticks {
        let step = vfr_steps[idx % vfr_steps.len()].min(target_ticks - elapsed_ticks);
        let pts = RationalTimeline::from_ticks(PTS0_TICKS + elapsed_ticks, TIMEBASE_DEN);
        let dur = RationalTimeline::from_ticks(step, TIMEBASE_DEN);
        let _ = tl.advance_vfr(pts, dur, SAMPLE_RATE);

        elapsed_ticks += step;
        if idx.is_multiple_of(10_000) || elapsed_ticks == target_ticks {
            let expected_idx = RationalTimeline::sample_index_at(
                RationalTime::new(PTS0_TICKS + elapsed_ticks, TIMEBASE_DEN),
                SAMPLE_RATE,
            );
            let actual_idx = RationalTimeline::sample_index_at(tl.cursor, SAMPLE_RATE);
            let diff_samples = actual_idx.abs_diff(expected_idx);
            let drift_ms = (diff_samples as f64 / f64::from(SAMPLE_RATE)) * 1000.0;
            assert!(
                drift_ms < 0.1,
                "VFR drift exceeded 0.1 ms at {elapsed_ticks} ticks: {drift_ms:.6} ms"
            );
        }
        idx += 1;
    }

    let final_sample = RationalTimeline::sample_index_at(tl.cursor, SAMPLE_RATE);
    assert_eq!(
        final_sample - start_sample,
        TEN_HOURS_SECS * u128::from(SAMPLE_RATE)
    );
}
