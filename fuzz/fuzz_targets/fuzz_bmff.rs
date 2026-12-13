#![no_main]

use libfuzzer_sys::fuzz_target;
use qhs_media::demux::bmff::{parse_ctts, parse_stco_or_co64, read_moov_checked, validate_box_depth};
use std::io::Cursor;

fuzz_target!(|data: &[u8]| {
    let mut cur = Cursor::new(data);
    let _ = validate_box_depth(&mut cur, 0, data.len() as u64, 1);
    let mut cur2 = Cursor::new(data);
    let _ = read_moov_checked(&mut cur2);
    let _ = parse_ctts(data);
    let _ = parse_stco_or_co64(b"co64", data);
});
