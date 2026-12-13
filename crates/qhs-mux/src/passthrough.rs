//! 100% Lossless Video Passthrough utilities (`Batch 4C`):
//!
//! Zero video decode or re-encode anywhere. Provides Annex B <-> AVCC/HVCC
//! start-code rewriting, Dolby Vision RPU (NAL 62) / EL (NAL 63) & HDR10+ T.35
//! SEI preservation checks, and pure-Rust SHA-256 verification.

/// Converts an Annex B NAL stream (`00 00 01` or `00 00 00 01` start codes)
/// into 4-byte length-prefixed AVCC/HVCC format without altering NAL payloads.
#[must_use]
pub fn annexb_to_avcc(annexb: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(annexb.len() + 16);
    let mut i = 0usize;
    let mut nal_start: Option<usize> = None;

    while i < annexb.len() {
        let sc_len = if i + 4 <= annexb.len() && annexb[i..i + 4] == [0, 0, 0, 1] {
            4
        } else if i + 3 <= annexb.len() && annexb[i..i + 3] == [0, 0, 1] {
            3
        } else {
            0
        };

        if sc_len > 0 {
            if let Some(start) = nal_start {
                let nal = &annexb[start..i];
                out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                out.extend_from_slice(nal);
            }
            i += sc_len;
            nal_start = Some(i);
        } else {
            i += 1;
        }
    }

    if let Some(start) = nal_start
        && start < annexb.len()
    {
        let nal = &annexb[start..];
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(nal);
    }
    out
}

/// Converts a 4-byte length-prefixed AVCC/HVCC packet back into Annex B (`00 00 00 01`).
#[must_use]
pub fn avcc_to_annexb(avcc: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(avcc.len() + 16);
    let mut pos = 0usize;
    while pos + 4 <= avcc.len() {
        let len =
            u32::from_be_bytes([avcc[pos], avcc[pos + 1], avcc[pos + 2], avcc[pos + 3]]) as usize;
        pos += 4;
        if pos + len > avcc.len() {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&avcc[pos..pos + len]);
        pos += len;
    }
    out
}

/// Returns `true` if a 4-byte length-prefixed HEVC packet contains Dolby Vision
/// RPU (`NAL 62`) or Enhancement Layer (`NAL 63`) NAL units.
#[must_use]
pub fn has_dolby_vision_nals_avcc(avcc: &[u8]) -> (bool, bool) {
    let mut has_rpu = false;
    let mut has_el = false;
    let mut pos = 0usize;
    while pos + 4 <= avcc.len() {
        let len =
            u32::from_be_bytes([avcc[pos], avcc[pos + 1], avcc[pos + 2], avcc[pos + 3]]) as usize;
        pos += 4;
        if len == 0 || pos + len > avcc.len() {
            break;
        }
        let nal_type = (avcc[pos] >> 1) & 0x3F;
        if nal_type == 62 {
            has_rpu = true;
        } else if nal_type == 63 {
            has_el = true;
        }
        pos += len;
    }
    (has_rpu, has_el)
}

/// Returns `true` if the payload contains ITU-T T.35 HDR10+ dynamic metadata (`0xB5 0x00 0x3C`).
#[must_use]
pub fn has_t35_hdr10_plus_sei(payload: &[u8]) -> bool {
    payload.windows(4).any(|w| w == [0xB5, 0x00, 0x3C, 0x00])
}

/// Pure-Rust SHA-256 digest over a slice of packet byte slices for lossless passthrough parity.
#[must_use]
pub fn sha256_packets<'a>(packets: impl IntoIterator<Item = &'a [u8]>) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let mut total_bits = 0u64;
    let mut block = [0u8; 64];
    let mut block_len = 0usize;

    let compress = |h: &mut [u32; 8], blk: &[u8; 64]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([blk[i * 4], blk[i * 4 + 1], blk[i * 4 + 2], blk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    };

    for pkt in packets {
        total_bits = total_bits.wrapping_add((pkt.len() as u64) * 8);
        let mut pos = 0usize;
        while pos < pkt.len() {
            let take = (64 - block_len).min(pkt.len() - pos);
            block[block_len..block_len + take].copy_from_slice(&pkt[pos..pos + take]);
            block_len += take;
            pos += take;
            if block_len == 64 {
                compress(&mut h, &block);
                block_len = 0;
            }
        }
    }

    block[block_len] = 0x80;
    block_len += 1;
    if block_len > 56 {
        block[block_len..64].fill(0);
        compress(&mut h, &block);
        block_len = 0;
    }
    block[block_len..56].fill(0);
    block[56..64].copy_from_slice(&total_bits.to_be_bytes());
    compress(&mut h, &block);

    let mut digest = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        digest[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}
