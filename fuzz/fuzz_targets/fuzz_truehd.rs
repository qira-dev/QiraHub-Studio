#![no_main]

use libfuzzer_sys::fuzz_target;
use qhs_media::codecs::{
    AudioDecoder, AudioFrameBuf, DecoderMode,
    truehd::{TrueHdDecoder, substream::split_m2ts_0x83_dual_stream},
};

fuzz_target!(|data: &[u8]| {
    if data.is_empty() {
        return;
    }
    let _ = split_m2ts_0x83_dual_stream(data);

    let mode = if (data[0] & 1) == 0 {
        DecoderMode::CoreBedOnly
    } else {
        DecoderMode::FullAtmosJoc
    };
    let mut dec = TrueHdDecoder::new(mode);
    let mut out = AudioFrameBuf::new();
    let _ = dec.decode_packet(data, &mut out);
    dec.flush();
});
