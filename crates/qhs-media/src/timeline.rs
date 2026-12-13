//! Keeps decoded frames on the container's presentation timeline.
//!
//! Two things move a decoded stream off the timeline: a track that starts
//! after time zero, and a packet that could not be decoded. The
//! [`TimelinePacker`] reads each packet's presentation timestamp and emits
//! silence for whatever is missing, so output sample `n` is always container
//! time `n / rate` and every subtitle lands where it was spoken.

/// Converts `(ticks, timescale)` to a number of frames at `rate`, rounded to
/// the nearest frame.
#[must_use]
pub(crate) fn ticks_to_frames(ticks: u64, timescale: u32, rate: u32) -> u64 {
    if timescale == 0 || rate == 0 {
        return 0;
    }
    let timescale = u128::from(timescale);
    // Twice the resolution, then integer division: `x + 0.5` rounds up.
    let scaled = u128::from(ticks) * u128::from(rate) * 2 + timescale;
    u64::try_from(scaled / (2 * timescale)).unwrap_or(u64::MAX)
}

/// What to do with one decoded packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placement {
    /// Frames of silence to emit before the packet.
    pub silence: u64,
    /// Frames already covered by earlier output, to drop from the packet.
    pub trim: u64,
}

impl Placement {
    /// The packet is emitted as it is.
    pub(crate) const AS_IS: Self = Self {
        silence: 0,
        trim: 0,
    };
}

/// Places packets on the timeline by their presentation timestamps.
pub(crate) struct TimelinePacker {
    /// Output position after the last packet placed, in source frames.
    cursor: u64,
    started: bool,
    /// Timestamp noise that is absorbed rather than corrected. Containers
    /// round their timestamps (Matroska to 1 ms), which is not a real gap.
    tolerance: u64,
}

impl TimelinePacker {
    /// A packer for a `rate` Hz stream that absorbs 2 ms of timestamp noise.
    pub(crate) fn new(rate: u32) -> Self {
        Self {
            cursor: 0,
            started: false,
            tolerance: (u64::from(rate) / 500).max(1),
        }
    }

    /// Places a packet of `frames` source frames whose presentation time is
    /// `start` frames from time zero (`None` when the track has no clock).
    ///
    /// `start` is the packet's timestamp *plus* whatever the decoder already
    /// trimmed, so a first packet that still begins before time zero carries
    /// codec delay the decoder did not cut, and that remainder is dropped.
    pub(crate) fn place(&mut self, start: Option<i64>, frames: u64) -> Placement {
        let Some(start) = start else {
            self.started = true;
            self.cursor = self.cursor.saturating_add(frames);
            return Placement::AS_IS;
        };
        if !self.started {
            self.started = true;
            let (silence, trim) = if start < 0 {
                (0, start.unsigned_abs().min(frames))
            } else {
                // A track that begins after time zero starts with silence.
                (start.unsigned_abs(), 0)
            };
            self.cursor = frames.saturating_sub(trim).saturating_add(silence);
            return Placement { silence, trim };
        }
        // Lock onto the container's clock: the next packet is expected right
        // after this one, wherever a lost packet left a hole. Timestamps
        // never run backwards from here, but stay safe if one does.
        let start = start.max(0).unsigned_abs();
        let previous = self.cursor;
        self.cursor = self.cursor.max(start.saturating_add(frames));
        if start > previous {
            let gap = start - previous;
            let silence = u64::from(gap > self.tolerance) * gap;
            return Placement { silence, trim: 0 };
        }
        let overlap = previous - start;
        let trim = if overlap > self.tolerance {
            overlap.min(frames)
        } else {
            0
        };
        Placement { silence: 0, trim }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 48 kHz has 96 frames of tolerance: 2 ms.
    fn packer() -> TimelinePacker {
        TimelinePacker::new(48_000)
    }

    #[test]
    fn a_track_that_starts_late_begins_with_silence() {
        let mut p = packer();
        assert_eq!(
            p.place(Some(95_040), 1024),
            Placement {
                silence: 95_040,
                trim: 0
            }
        );
        // And the next packet follows immediately.
        assert_eq!(p.place(Some(96_064), 1024), Placement::AS_IS);
    }

    #[test]
    fn cursor_never_rewinds_on_overlapping_packet() {
        let mut p = packer();
        assert_eq!(p.place(Some(0), 2000), Placement::AS_IS);
        // Packet starts 500 frames early and only has 200 frames: cursor must stay at 2000.
        assert_eq!(
            p.place(Some(1500), 200),
            Placement {
                silence: 0,
                trim: 200
            }
        );
        // Next packet at 2000 has 0 gap, not 300 frames of false silence.
        assert_eq!(p.place(Some(2000), 1000), Placement::AS_IS);
    }

    #[test]
    fn a_track_that_starts_at_zero_is_untouched() {
        let mut p = packer();
        assert_eq!(p.place(Some(0), 1152), Placement::AS_IS);
        assert_eq!(p.place(Some(1152), 1152), Placement::AS_IS);
        assert_eq!(p.place(Some(2304), 1152), Placement::AS_IS);
    }

    #[test]
    fn codec_delay_the_decoder_already_cut_adds_nothing() {
        // MP3: the reader stamps the first packet at -1105 and the decoder
        // hands over the 47 frames that follow time zero.
        let mut p = packer();
        assert_eq!(p.place(Some(0), 47), Placement::AS_IS);
        assert_eq!(p.place(Some(47), 1152), Placement::AS_IS);
    }

    #[test]
    fn codec_delay_left_in_the_stream_is_dropped() {
        // WebM Opus: the first packet is stamped 6 ms before zero and comes
        // out whole (960 frames at 48 kHz), 288 of which precede time zero.
        let mut p = packer();
        assert_eq!(
            p.place(Some(-288), 960),
            Placement {
                silence: 0,
                trim: 288
            }
        );
        // The next packet is at 15 ms: 672 frames of audio follow it.
        assert_eq!(p.place(Some(720), 960), Placement::AS_IS);
    }

    #[test]
    fn a_first_packet_entirely_before_time_zero_contributes_nothing() {
        let mut p = packer();
        assert_eq!(
            p.place(Some(-2000), 960),
            Placement {
                silence: 0,
                trim: 960
            }
        );
        assert_eq!(p.place(Some(40), 960), Placement::AS_IS);
    }

    #[test]
    fn a_lost_packet_becomes_silence_of_its_own_length() {
        let mut p = packer();
        p.place(Some(0), 1024);
        // Packet at 1024 failed to decode; the next one is presented at 2048.
        assert_eq!(
            p.place(Some(2048), 1024),
            Placement {
                silence: 1024,
                trim: 0
            }
        );
        assert_eq!(p.place(Some(3072), 1024), Placement::AS_IS);
    }

    #[test]
    fn a_big_jump_in_the_middle_is_silence() {
        let mut p = packer();
        p.place(Some(0), 960);
        // Two seconds of audio are missing from the stream.
        assert_eq!(
            p.place(Some(97_920), 960),
            Placement {
                silence: 96_960,
                trim: 0
            }
        );
    }

    #[test]
    fn timestamp_rounding_is_not_a_gap() {
        // Matroska stores whole milliseconds. An AAC frame is 1 024 samples,
        // which is 21.333 ms at 48 kHz, so its timestamps wander by up to a
        // millisecond either side of the true time (1 ms = 48 frames).
        let mut p = packer();
        for (millis, _) in [(0u64, 0), (21, 1), (43, 2), (64, 3), (85, 4), (107, 5)] {
            let at = p.place(Some((millis * 48) as i64), 1024);
            assert_eq!(at, Placement::AS_IS, "packet presented at {millis} ms");
        }
    }

    #[test]
    fn a_packet_that_replays_time_is_trimmed_to_what_is_new() {
        let mut p = packer();
        p.place(Some(0), 4096);
        // The next packet overlaps 1000 frames of what was already emitted.
        assert_eq!(
            p.place(Some(3096), 4096),
            Placement {
                silence: 0,
                trim: 1000
            }
        );
        // A packet that lies entirely in the past contributes nothing.
        assert_eq!(
            p.place(Some(0), 1000),
            Placement {
                silence: 0,
                trim: 1000
            }
        );
    }

    #[test]
    fn a_track_without_a_clock_is_passed_through() {
        let mut p = packer();
        assert_eq!(p.place(None, 1024), Placement::AS_IS);
        assert_eq!(p.place(None, 1024), Placement::AS_IS);
    }

    #[test]
    fn an_empty_packet_still_sets_the_clock() {
        let mut p = packer();
        assert_eq!(
            p.place(Some(48_000), 0),
            Placement {
                silence: 48_000,
                trim: 0
            }
        );
        assert_eq!(p.place(Some(48_000), 960), Placement::AS_IS);
    }

    #[test]
    fn ticks_round_to_the_nearest_frame() {
        // 1024 ticks of the 48 kHz media timescale are 1024 frames.
        assert_eq!(ticks_to_frames(1024, 48_000, 48_000), 1024);
        // 1.978 s is 94 944 frames at 48 kHz.
        assert_eq!(ticks_to_frames(1978, 1000, 48_000), 94_944);
        assert_eq!(ticks_to_frames(3000, 1000, 16_000), 48_000);
        // 100 ms at 44.1 kHz is 4410 frames.
        assert_eq!(ticks_to_frames(100, 1000, 44_100), 4410);
        // Half a frame rounds up.
        assert_eq!(ticks_to_frames(1, 96_000, 48_000), 1);
        assert_eq!(ticks_to_frames(1, 192_000, 48_000), 0);
        assert_eq!(ticks_to_frames(5, 0, 48_000), 0);
        assert_eq!(ticks_to_frames(u64::MAX, 1, 48_000), u64::MAX);
    }
}
