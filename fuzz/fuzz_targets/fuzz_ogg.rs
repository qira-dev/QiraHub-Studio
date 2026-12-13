#![no_main]

use libfuzzer_sys::fuzz_target;
use qhs_media::demux::ogg::parse_ogg_page;

fuzz_target!(|data: &[u8]| {
    let _ = parse_ogg_page(data);
});
