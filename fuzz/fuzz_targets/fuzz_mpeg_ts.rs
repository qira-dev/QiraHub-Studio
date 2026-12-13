#![no_main]

use libfuzzer_sys::fuzz_target;
use qhs_media::demux::mpeg_ts::{
    BoundedPesAccumulator, detect_ts_stride, estimate_ts_duration_ms, split_pid_0x83,
    unwrap_adts_frame, unwrap_latm_frame,
};

fuzz_target!(|data: &[u8]| {
    if let Some(stride) = detect_ts_stride(data) {
        let _ = estimate_ts_duration_ms(data, data, stride);
    }
    let mut pes = BoundedPesAccumulator::new(true);
    let _ = pes.push(data);
    let _ = unwrap_adts_frame(data);
    let _ = unwrap_latm_frame(data);
    let _ = split_pid_0x83(data);
});
