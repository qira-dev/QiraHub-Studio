#![no_main]

use libfuzzer_sys::fuzz_target;
use qhs_media::codecs::{
    AudioDecoder, AudioFrameBuf,
    wma::{WmaDecoder, tables::WmaVersion},
};

fuzz_target!(|data: &[u8]| {
    if data.is_empty() {
        return;
    }
    let version = match data[0] & 3 {
        0 => WmaVersion::V1,
        1 => WmaVersion::V2,
        2 => WmaVersion::Pro,
        _ => WmaVersion::Lossless,
    };
    let mut dec = WmaDecoder::new(version, 48_000, 2, 128);
    let mut out = AudioFrameBuf::new();
    let _ = dec.decode_packet(&data[1..], &mut out);
    dec.flush();
});
