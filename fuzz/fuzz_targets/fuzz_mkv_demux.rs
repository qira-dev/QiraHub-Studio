#![no_main]

use libfuzzer_sys::fuzz_target;
use qhs_media::demux::mkv_demux::{parse_block_group, unpack_mkv_block, validate_ebml_depth};

fuzz_target!(|data: &[u8]| {
    let _ = validate_ebml_depth(data, 1);
    let _ = unpack_mkv_block(data, 0, 100_000, &[]);
    let _ = parse_block_group(data, 0, 100_000, &[]);
});
