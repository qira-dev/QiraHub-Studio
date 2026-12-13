#![no_main]

use libfuzzer_sys::fuzz_target;
use qhs_media::codecs::{
    AudioDecoder, AudioFrameBuf, DecoderMode,
    dts::{DtsDecoder, sync::normalize_dts_bitstream},
};

fuzz_target!(|data: &[u8]| {
    if data.is_empty() {
        return;
    }
    let mut scratch = Vec::new();
    let _ = normalize_dts_bitstream(data, &mut scratch);

    let mode = if (data[0] & 1) == 0 {
        DecoderMode::CoreBedOnly
    } else {
        DecoderMode::FullAtmosJoc
    };
    let mut dec = DtsDecoder::new(mode);
    let mut out = AudioFrameBuf::new();
    let _ = dec.decode_packet(data, &mut out);
    dec.flush();
});
