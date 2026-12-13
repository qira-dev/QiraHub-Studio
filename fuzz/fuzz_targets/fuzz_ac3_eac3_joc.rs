#![no_main]

use libfuzzer_sys::fuzz_target;
use qhs_media::codecs::{
    AudioDecoder, AudioFrameBuf, DecoderMode,
    ac3::{Ac3Decoder, sync::parse_frame_header},
};

fuzz_target!(|data: &[u8]| {
    if data.is_empty() {
        return;
    }
    let _ = parse_frame_header(data);

    let mode = if (data[0] & 1) == 0 {
        DecoderMode::CoreBedOnly
    } else {
        DecoderMode::FullAtmosJoc
    };

    let mut dec = Ac3Decoder::new(mode);
    let mut out = AudioFrameBuf::new();
    let _ = dec.decode_packet(data, &mut out);
    dec.flush();
});
