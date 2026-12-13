//! DSP pre-conditioning (`plan/03`, section 2): the `80 Hz` Butterworth
//! high-pass and the gentle dialogue AGC.

use std::f64::consts::PI;

/// A second-order IIR biquad in direct form I.
///
/// Coefficients are designed in `f64` and applied in `f32`; the 80 Hz corner
/// at a 16 kHz rate is far enough from the unit circle that the conversion
/// does not move the poles.
#[derive(Clone, Debug)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl Biquad {
    /// 2nd-order Butterworth high-pass at `fc` Hz for a `fs` Hz stream.
    ///
    /// Analog prototype `s² / (s² + √2·ωc·s + ωc²)` under the bilinear
    /// transform `s = 2·fs·(1 − z⁻¹)/(1 + z⁻¹)`.
    #[must_use]
    pub fn butterworth_hpf(fc: f64, fs: f64) -> Self {
        let c = 2.0 * fs;
        let wc = 2.0 * PI * fc;
        let sqrt2 = std::f64::consts::SQRT_2;
        let d0 = c * c + sqrt2 * wc * c + wc * wc;
        Self {
            b0: (c * c / d0) as f32,
            b1: (-2.0 * c * c / d0) as f32,
            b2: (c * c / d0) as f32,
            a1: ((-2.0 * c * c + 2.0 * wc * wc) / d0) as f32,
            a2: ((c * c - sqrt2 * wc * c + wc * wc) / d0) as f32,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    /// The engine's `80 Hz` high-pass for `16 kHz` audio.
    #[must_use]
    pub fn hpf_80hz_16k() -> Self {
        Self::butterworth_hpf(80.0, 16_000.0)
    }

    /// Filters one sample. Non-finite inputs are treated as `0.0` and any
    /// non-finite filter state is reset so a single corrupt sample cannot
    /// latch the filter permanently.
    pub fn tick(&mut self, x: f32) -> f32 {
        let x = if x.is_finite() { x } else { 0.0 };
        let y = self.b0 * x + self.x1 * self.b1 + self.x2 * self.b2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        if !y.is_finite() {
            self.x1 = 0.0;
            self.x2 = 0.0;
            self.y1 = 0.0;
            self.y2 = 0.0;
            return 0.0;
        }
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    /// Filters `samples` in place.
    pub fn process(&mut self, samples: &mut [f32]) {
        for sample in samples.iter_mut() {
            *sample = self.tick(*sample);
        }
    }
}

/// AGC block length in samples: 10 ms at 16 kHz.
pub const AGC_FRAME: usize = 160;

/// Above this level the output is compressed instead of cut off.
const KNEE: f32 = 0.95;

/// The largest RMS a block is let out at, whatever the gain was. A block
/// that would exceed it is brought down to it before it is played, so a
/// shout after a whisper is never squashed.
const CEILING: f32 = 0.5;

/// Gentle dialogue AGC (`plan/03`, section 2).
///
/// The gain follows the loud speech of the last few seconds, not the level
/// of the moment, and it is frozen while the signal is far below that level.
/// A quiet line is brought up and a loud one brought down, but the noise in
/// a pause is left at the gain the speech around it has: the AGC never
/// trades signal-to-noise ratio for loudness.
///
/// The level it follows is smoothed over 150 ms before it is held, so one
/// transient does not duck the sentence after it. A block that would come
/// out above [`CEILING`] is caught in the block itself.
#[derive(Clone, Copy, Debug)]
pub struct RmsAgc {
    /// The level the loudest recent speech is brought to, as the RMS of a
    /// 10 ms block.
    target_peak: f32,
    min_gain: f32,
    max_gain: f32,
    /// How much of the way the smoothed level moves towards the current
    /// block's level: a 150 ms time constant.
    smooth: f32,
    /// Per-block multiplier of the held peak: a 4 s time constant.
    hold: f32,
    /// How much of the way to a *lower* gain is taken per block. A loud
    /// signal must be caught quickly.
    attack: f32,
    /// How much of the way to a *higher* gain is taken per block. Raising
    /// the gain is done slowly, so it does not pump.
    release: f32,
    /// A block below this share of the held peak is a pause, and the gain
    /// is not raised in it.
    pause_share: f32,
    /// The smoothed recent level.
    smooth_level: f32,
    /// The held peak level.
    peak: f32,
    gain: f32,
    /// The block being assembled.
    block: [f32; AGC_FRAME],
    filled: usize,
}

impl Default for RmsAgc {
    fn default() -> Self {
        Self::gentle()
    }
}

impl RmsAgc {
    /// The engine's gentle AGC: peaks to about `-16 dBFS`, never more than
    /// `+24 dB` or less than `-12 dB` of gain.
    #[must_use]
    pub fn gentle() -> Self {
        Self {
            target_peak: 0.16,
            min_gain: 0.25,
            max_gain: 16.0,
            smooth: 1.0 / 15.0,
            hold: (-0.01_f64 / 4.0).exp() as f32,
            attack: 0.35,
            release: 0.02,
            pause_share: 0.10,
            smooth_level: 0.0,
            peak: 0.0,
            gain: 1.0,
            block: [0.0; AGC_FRAME],
            filled: 0,
        }
    }

    /// The gain currently applied.
    #[must_use]
    pub fn gain(&self) -> f32 {
        self.gain
    }

    /// The held peak the gain is computed from.
    #[must_use]
    pub fn peak(&self) -> f32 {
        self.peak
    }

    /// Conditions `input` and appends it to `output`.
    ///
    /// A block is measured before its gain is applied to it, so `output`
    /// trails `input` by up to one 10 ms block until [`flush`](RmsAgc::flush).
    /// Sample for sample, the output is the input at the same position.
    pub fn process(&mut self, input: &[f32], output: &mut Vec<f32>) {
        for &sample in input {
            self.block[self.filled] = sample;
            self.filled += 1;
            if self.filled == AGC_FRAME {
                self.condition(AGC_FRAME);
                output.extend_from_slice(&self.block);
                self.filled = 0;
            }
        }
    }

    /// Conditions and appends the final partial block.
    pub fn flush(&mut self, output: &mut Vec<f32>) {
        if self.filled > 0 {
            self.condition(self.filled);
            output.extend_from_slice(&self.block[..self.filled]);
            self.filled = 0;
        }
    }

    /// Sets the gain from the block's own level, then applies it.
    fn condition(&mut self, len: usize) {
        for sample in &mut self.block[..len] {
            if !sample.is_finite() {
                *sample = 0.0;
            }
        }
        // The *input* is measured. Measuring after the gain would close a
        // feedback loop that converges on `sqrt(target/rms)`.
        let energy: f64 = self.block[..len]
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum();
        let rms = (energy / len as f64).sqrt() as f32;
        let rms = if rms.is_finite() { rms } else { 0.0 };

        // The loud speech of the last few seconds: smoothed, then held.
        self.smooth_level += (rms - self.smooth_level) * self.smooth;
        self.peak = self.smooth_level.max(self.peak * self.hold);
        let desired = (self.target_peak / self.peak.max(1e-6)).clamp(self.min_gain, self.max_gain);

        if rms * self.gain > CEILING {
            // Too loud to let through at the gain there was. Bring it down
            // now, in this block.
            self.gain = (CEILING / rms).max(self.min_gain);
        } else if desired < self.gain {
            self.gain += (desired - self.gain) * self.attack;
        } else if rms > self.peak * self.pause_share {
            // Digital silence, where the peak is zero, is a pause too.
            self.gain += (desired - self.gain) * self.release;
        }

        for sample in &mut self.block[..len] {
            *sample = limit(*sample * self.gain);
        }
    }
}

/// Soft saturation above [`KNEE`]: the signal approaches full scale
/// asymptotically instead of being cut off.
fn limit(x: f32) -> f32 {
    let magnitude = x.abs();
    if magnitude <= KNEE {
        return x;
    }
    let over = (magnitude - KNEE) / (1.0 - KNEE);
    x.signum() * (KNEE + (1.0 - KNEE) * over.tanh())
}

/// The ASR pre-conditioning of `plan/03`, section 2 as one streaming stage:
/// the `80 Hz` high-pass followed by the AGC.
///
/// The VAD deliberately runs on the high-passed audio *before* the AGC. Its
/// decisions are all relative to an adaptive noise floor, so it needs no
/// help with level, and a time-varying gain can only blur its picture.
#[derive(Debug)]
pub struct Conditioner {
    hpf: Biquad,
    agc: RmsAgc,
}

impl Default for Conditioner {
    fn default() -> Self {
        Self::new()
    }
}

impl Conditioner {
    /// The engine's conditioning for `16 kHz` audio.
    #[must_use]
    pub fn new() -> Self {
        Self {
            hpf: Biquad::hpf_80hz_16k(),
            agc: RmsAgc::gentle(),
        }
    }

    /// High-pass filters and levels `input`, appending it to `output`.
    pub fn process(&mut self, input: &[f32], output: &mut Vec<f32>) {
        let mut filtered = input.to_vec();
        self.hpf.process(&mut filtered);
        self.agc.process(&filtered, output);
    }

    /// Appends what is still in the pipeline. The output is then as long as
    /// the input was.
    pub fn flush(&mut self, output: &mut Vec<f32>) {
        self.agc.flush(output);
    }

    /// The AGC's current gain.
    #[must_use]
    pub fn gain(&self) -> f32 {
        self.agc.gain()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Peak absolute value of a slice.
    fn peak_of(signal: &[f32]) -> f32 {
        signal.iter().fold(0.0f32, |m, &x| m.max(x.abs()))
    }

    /// RMS of a slice.
    fn rms_of(signal: &[f32]) -> f32 {
        (signal.iter().map(|&x| x * x).sum::<f32>() / signal.len().max(1) as f32).sqrt()
    }

    /// The largest RMS of any 10 ms block.
    fn loudest_block(signal: &[f32]) -> f32 {
        signal.chunks(AGC_FRAME).map(rms_of).fold(0.0, f32::max)
    }

    /// A tone of a steady RMS, `seconds` long, as samples from `start`.
    fn tone(seconds: f64, rms: f32, start: f64) -> Vec<f32> {
        (0..(seconds * 16_000.0) as usize)
            .map(|i| {
                let t = start + i as f64 / 16_000.0;
                (f64::from(rms) * std::f64::consts::SQRT_2 * (2.0 * PI * 300.0 * t).sin()) as f32
            })
            .collect()
    }

    /// Deterministic white noise of a given RMS.
    fn hiss(seconds: f64, rms: f32) -> Vec<f32> {
        let mut state = 0x243F_6A88u64;
        (0..(seconds * 16_000.0) as usize)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                // Uniform in -1..1 has an RMS of 1/sqrt(3).
                let uniform = ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
                uniform * 3.0f64.sqrt() as f32 * rms
            })
            .collect()
    }

    fn run(input: &[f32]) -> (Vec<f32>, RmsAgc) {
        let mut output = Vec::with_capacity(input.len());
        let mut agc = RmsAgc::gentle();
        agc.process(input, &mut output);
        agc.flush(&mut output);
        assert_eq!(output.len(), input.len(), "nothing is added or lost");
        (output, agc)
    }

    #[test]
    fn the_hpf_kills_rumble_and_keeps_speech_fundamentals() {
        let n = 16_000;
        let rumble: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 20.0 * i as f64 / 16_000.0).sin() as f32)
            .collect();
        let voice: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 200.0 * i as f64 / 16_000.0).sin() as f32)
            .collect();
        let mut rumble = rumble;
        let mut voice = voice;
        Biquad::hpf_80hz_16k().process(&mut rumble);
        Biquad::hpf_80hz_16k().process(&mut voice);
        // Skip 50 ms of settling.
        let (rumble, voice) = (&rumble[800..], &voice[800..]);
        assert!(
            peak_of(rumble) < 0.2 * peak_of(voice),
            "20 Hz {}",
            peak_of(rumble)
        );
        assert!(peak_of(voice) > 0.9, "200 Hz {}", peak_of(voice));
    }

    #[test]
    fn the_hpf_is_a_second_order_butterworth() {
        // At the corner a Butterworth is 3 dB down.
        let mut at_corner: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * PI * 80.0 * i as f64 / 16_000.0).sin() as f32)
            .collect();
        let mut reference: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * PI * 800.0 * i as f64 / 16_000.0).sin() as f32)
            .collect();
        Biquad::hpf_80hz_16k().process(&mut at_corner);
        Biquad::hpf_80hz_16k().process(&mut reference);
        // 500 ms is long enough for an 80 Hz tone to settle.
        let ratio = rms_of(&at_corner[8_000..]) / rms_of(&reference[8_000..]);
        assert!(
            (f64::from(ratio) - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.02,
            "corner gain {ratio}"
        );
        // An octave below the corner a second-order Butterworth is at
        // 1 / sqrt(1 + 2^4), on its way to 12 dB per octave.
        let mut low: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * PI * 40.0 * i as f64 / 16_000.0).sin() as f32)
            .collect();
        Biquad::hpf_80hz_16k().process(&mut low);
        let below = rms_of(&low[8_000..]) / rms_of(&reference[8_000..]);
        assert!(
            (f64::from(below) - 1.0 / 17.0f64.sqrt()).abs() < 0.01,
            "an octave down: {below}"
        );
        // And two octaves down it is at 1 / sqrt(1 + 2^8).
        let mut lower: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * PI * 20.0 * i as f64 / 16_000.0).sin() as f32)
            .collect();
        Biquad::hpf_80hz_16k().process(&mut lower);
        let lower = rms_of(&lower[8_000..]) / rms_of(&reference[8_000..]);
        assert!(
            (f64::from(lower) - 1.0 / 257.0f64.sqrt()).abs() < 0.002,
            "two octaves down: {lower}"
        );
    }

    #[test]
    fn the_hpf_ring_out_is_over_in_tens_of_milliseconds() {
        // A tone that stops dead. How long the filter rings afterwards is
        // how long a word's end is drawn out for the VAD.
        let mut samples: Vec<f32> = (0..16_000)
            .map(|i| {
                if (i as f64 / 16_000.0) < 0.5 {
                    (2.0 * PI * 200.0 * i as f64 / 16_000.0).sin() as f32
                } else {
                    0.0
                }
            })
            .collect();
        Biquad::hpf_80hz_16k().process(&mut samples);
        let before = rms_of(&samples[7_200..8_000]);
        // About 30 dB down every 10 ms.
        assert!(rms_of(&samples[8_000..8_320]) < before / 5.0);
        assert!(rms_of(&samples[8_320..8_640]) < before / 30.0);
        assert!(rms_of(&samples[9_600..10_000]) < before / 1_000.0);
    }

    #[test]
    fn quiet_dialogue_is_brought_up() {
        // -40 dBFS: the AGC's full +24 dB, to about -16 dBFS.
        let (output, agc) = run(&tone(3.0, 0.01, 0.0));
        assert!((agc.gain() - 16.0).abs() < 0.3, "gain {}", agc.gain());
        let level = rms_of(&output[32_000..]);
        assert!((level - 0.16).abs() < 0.01, "output RMS {level}");
    }

    #[test]
    fn loud_dialogue_is_brought_down_to_the_least_gain() {
        // -3 dBFS in: the gain lands on its -12 dB floor, at about -5.5 dBFS.
        let (output, agc) = run(&tone(2.0, 0.7, 0.0));
        assert!((agc.gain() - 0.25).abs() < 0.01, "gain {}", agc.gain());
        assert!(peak_of(&output) <= 1.0);
        assert!(peak_of(&output) > 0.2, "the signal is still there");
        let level = rms_of(&output[16_000..]);
        assert!((level - 0.175).abs() < 0.01, "output RMS {level}");
    }

    #[test]
    fn a_shout_after_a_boosted_whisper_is_never_squashed() {
        // Two seconds of whisper, brought up 24 dB, then a shout.
        let mut input = tone(2.0, 0.01, 0.0);
        input.extend(tone(1.0, 0.5, 2.0));
        let (output, agc) = run(&input);
        let shout = &output[32_000..];
        // Every block of it comes out at no more than the ceiling, instead
        // of at 16 times the signal, and the limiter never had to act.
        assert!(
            loudest_block(shout) <= CEILING * 1.05,
            "{}",
            loudest_block(shout)
        );
        assert!(peak_of(shout) < KNEE, "{}", peak_of(shout));
        // It settles: the last 200 ms is at the target, and 200 ms in it is
        // within 3 dB of that.
        let settled = rms_of(&shout[14_400..]);
        assert!((settled - 0.16).abs() < 0.01, "settled RMS {settled}");
        let early = rms_of(&shout[3_200..4_800]);
        assert!(early < settled * 1.9, "still {} at 200 ms", early / settled);
        assert!((agc.gain() - 0.32).abs() < 0.02, "gain {}", agc.gain());
    }

    #[test]
    fn the_gain_does_not_follow_the_level_of_the_moment() {
        // The level moves up and down by 12 dB at the syllable rate. The
        // gain must stay put instead of riding it.
        let mut input = Vec::new();
        let mut t = 0.0;
        while input.len() < 16_000 * 4 {
            let loud = (2.0 * PI * 3.0 * t).sin() > 0.0;
            let block = tone(0.01, if loud { 0.2 } else { 0.05 }, t);
            t += 0.01;
            input.extend(block);
        }
        let (output, agc) = run(&input);
        // Between the gain for the loud half alone and for the quiet half.
        assert!(
            agc.gain() > 0.16 / 0.2 && agc.gain() < 0.16 / 0.05,
            "gain {}",
            agc.gain()
        );
        // So the loud and the quiet syllables come out 12 dB apart, as they
        // went in.
        let mut loud = 0.0;
        let mut quiet = 0.0;
        for (i, chunk) in output[16_000..].chunks(AGC_FRAME).enumerate() {
            if (2.0 * PI * 3.0 * (16_000 + i * AGC_FRAME) as f64 / 16_000.0).sin() > 0.0 {
                loud += rms_of(chunk);
            } else {
                quiet += rms_of(chunk);
            }
        }
        let separation = 20.0 * (loud / quiet).log10();
        assert!(
            (separation - 12.0).abs() < 1.5,
            "syllables came out {separation} dB apart"
        );
    }

    #[test]
    fn one_transient_does_not_duck_the_sentence_after_it() {
        // A click 20 dB over the dialogue, then the dialogue going on.
        let mut input = tone(2.0, 0.1, 0.0);
        let click_at = input.len();
        for i in 0..AGC_FRAME {
            let t = (click_at + i) as f64 / 16_000.0;
            input.push((0.1 * 10.0f64.sqrt() * (2.0 * PI * 1_000.0 * t).sin()) as f32);
        }
        input.extend(tone(1.0, 0.1, 0.0));
        let (output, _) = run(&input);
        let before = rms_of(&output[click_at - 8_000..click_at]);
        // The 200 ms after the click is within 3 dB of the 500 ms before it.
        let after = rms_of(&output[click_at + AGC_FRAME..click_at + AGC_FRAME + 3_200]);
        assert!(after > before / 1.9, "ducked from {before} to {after}");
    }

    #[test]
    fn the_noise_in_a_pause_is_not_pumped_up() {
        // Two seconds of dialogue, then two seconds of hiss whose RMS is
        // 30 dB below it.
        let mut input = Vec::new();
        input.extend(tone(2.0, 0.1, 0.0));
        let noise = hiss(2.0, 0.1 / 10.0f64.powf(30.0 / 20.0) as f32);
        let noise_start = input.len();
        input.extend(noise);
        let (output, agc) = run(&input);

        // The gain at the end of the speech, and at the end of the pause.
        let (speech_out, at_speech_end) = run(&input[..noise_start]);
        let speech_gain = at_speech_end.gain();
        assert!(
            agc.gain() <= speech_gain * 1.01,
            "the gain rose from {speech_gain} to {} in the pause",
            agc.gain()
        );
        // Which means the pause is still 30 dB below the speech.
        let speech = rms_of(&speech_out[8_000..]);
        let pause = rms_of(&output[noise_start + 8_000..]);
        let distance = 20.0 * (speech / pause).log10();
        assert!(
            (distance - 30.0).abs() < 2.5,
            "the pause is {distance} dB below the speech"
        );
    }

    #[test]
    fn a_whisper_after_a_shout_is_still_heard() {
        // The held peak decays, so a passage far quieter than what came
        // before is eventually brought up too.
        let mut input = tone(1.0, 0.5, 0.0);
        input.extend(tone(30.0, 0.005, 1.0));
        let (output, agc) = run(&input);
        assert!(agc.gain() > 8.0, "the gain relaxed to {}", agc.gain());
        assert!(rms_of(&output[30 * 16_000..]) > 0.05);
    }

    #[test]
    fn digital_silence_leaves_the_gain_where_it_is() {
        let (output, agc) = run(&vec![0.0f32; 16_000]);
        assert!(output.iter().all(|&x| x == 0.0));
        assert_eq!(agc.gain(), 1.0);
        assert_eq!(agc.peak(), 0.0);

        // And after dialogue, ten seconds of it change nothing.
        let mut input = tone(2.0, 0.01, 0.0);
        let before_silence = input.len();
        input.extend(vec![0.0; 16_000 * 10]);
        let mut output = Vec::new();
        let mut agc = RmsAgc::gentle();
        agc.process(&input[..before_silence], &mut output);
        let held = agc.gain();
        agc.process(&input[before_silence..], &mut output);
        agc.flush(&mut output);
        assert_eq!(agc.gain(), held, "ten seconds of silence changed the gain");
    }

    #[test]
    fn the_gain_stays_inside_its_bounds() {
        for level in [1e-5f32, 0.001, 1.0, 5.0] {
            let (_, agc) = run(&tone(4.0, level, 0.0));
            assert!(
                agc.gain() <= 16.0 && agc.gain() >= 0.25,
                "{level}: {}",
                agc.gain()
            );
        }
    }

    #[test]
    fn nothing_comes_out_above_the_ceiling() {
        // Every kind of signal at once: the output is bounded block by block.
        let mut input = tone(1.0, 0.002, 0.0);
        input.extend(tone(0.1, 0.9, 1.0));
        input.extend(hiss(0.5, 0.3));
        input.extend(tone(0.1, 0.9, 1.6));
        input.extend(tone(1.0, 0.004, 1.7));
        let (output, _) = run(&input);
        assert!(peak_of(&output) <= 1.0);
        assert!(
            loudest_block(&output) <= CEILING * 1.05,
            "{}",
            loudest_block(&output)
        );
    }

    #[test]
    fn the_output_is_the_input_sample_for_sample() {
        // Fed whole, and in pieces of every small size: the same output.
        let mut input = tone(0.5, 0.01, 0.0);
        input.extend(hiss(0.3, 0.3));
        input.extend(tone(0.5, 0.02, 0.8));
        let (whole, whole_agc) = run(&input);
        for piece in [1usize, 7, 159, AGC_FRAME, 161, 1_000] {
            let mut output = Vec::new();
            let mut agc = RmsAgc::gentle();
            for chunk in input.chunks(piece) {
                agc.process(chunk, &mut output);
            }
            agc.flush(&mut output);
            assert_eq!(output.len(), input.len(), "pieces of {piece}");
            assert_eq!(output, whole, "pieces of {piece}");
            assert_eq!(agc.gain(), whole_agc.gain());
        }
    }

    #[test]
    fn the_limiter_is_transparent_below_its_knee_and_never_crosses_full_scale() {
        for x in [-0.95f32, -0.5, 0.0, 0.3, 0.95] {
            assert_eq!(limit(x), x);
        }
        assert!(limit(1.0) < 1.0 && limit(1.0) > 0.95);
        // It approaches full scale, and never crosses it.
        assert!(limit(100.0) <= 1.0 && limit(100.0) > 0.99);
        assert!(limit(-100.0) >= -1.0 && limit(-100.0) < -0.99);
        assert!(limit(f32::MAX) <= 1.0 && limit(f32::MIN) >= -1.0);
        assert_eq!(limit(0.5).signum(), limit(2.0).signum());
    }

    #[test]
    fn the_conditioner_high_passes_then_levels() {
        // 20 Hz carries all the input's power. The AGC will amplify whatever
        // is left of it, so judge the filter by the output with the gain
        // taken back out: two octaves below the corner a Butterworth keeps
        // 1 / sqrt(257) of it, 0.062.
        let rumble: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * PI * 20.0 * i as f64 / 16_000.0).sin() as f32)
            .collect();
        let mut output = Vec::new();
        let mut conditioner = Conditioner::new();
        conditioner.process(&rumble, &mut output);
        conditioner.flush(&mut output);
        assert_eq!(output.len(), rumble.len());
        let left = rms_of(&output[8_000..]) / conditioner.gain() / 0.707;
        assert!(
            (left - 0.062).abs() < 0.006,
            "of the rumble is left: {left}"
        );

        // And speech comes out at the AGC's level.
        let speech = tone(2.0, 0.01, 0.0);
        let mut output = Vec::new();
        let mut conditioner = Conditioner::new();
        conditioner.process(&speech, &mut output);
        conditioner.flush(&mut output);
        assert_eq!(output.len(), speech.len());
        assert!((rms_of(&output[16_000..]) - 0.16).abs() < 0.02);
        assert!(conditioner.gain() > 14.0);
    }

    #[test]
    fn non_finite_sample_does_not_latch_biquad_or_agc() {
        let mut sig = tone(0.5, 0.1, 0.0);
        sig[100] = f32::NAN;
        sig[101] = f32::INFINITY;
        sig[102] = f32::NEG_INFINITY;
        let mut out = Vec::new();
        let mut cond = Conditioner::new();
        cond.process(&sig, &mut out);
        cond.flush(&mut out);
        assert_eq!(out.len(), sig.len());
        assert!(out.iter().all(|x| x.is_finite()));
        assert!(
            rms_of(&out[4_000..]) > 0.05,
            "signal after NaN must recover"
        );
    }
}
