#![no_main]

use libfuzzer_sys::fuzz_target;
use qhs_media::demux::asf::{parse_asf_data_packet, parse_asf_header};

fuzz_target!(|data: &[u8]| {
    let _ = parse_asf_header(data);
    let _ = parse_asf_data_packet(data);
});
