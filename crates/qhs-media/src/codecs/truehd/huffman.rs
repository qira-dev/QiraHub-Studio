//! TrueHD / MLP `const` flat Huffman LUTs (tables 1–3) + `lsb_bypass`.

use qhs_asm_kernels::MsbBitReader;

/// Huffman table entry: `(value_offset, bit_len)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HuffEntry {
    /// Decoded signed symbol value.
    pub val: i8,
    /// Number of bits consumed (`1..=8`).
    pub len: u8,
}

/// Compile-time flat 256-entry Huffman LUT for table `1..=3` (8-bit prefix lookup).
const fn build_mlp_huff_lut(table_id: u8) -> [HuffEntry; 256] {
    let mut lut = [HuffEntry { val: 0, len: 1 }; 256];
    let mut idx = 0usize;
    while idx < 256 {
        let byte = idx as u8;
        let lz = byte.leading_zeros() as u8;
        let entry = match table_id {
            1 => {
                // Table 1: symmetric unary-coded residual [-7..+7]
                if lz == 0 {
                    HuffEntry { val: 0, len: 1 }
                } else {
                    let len = if lz + 2 < 8 { lz + 2 } else { 8 };
                    let sign = ((byte >> (8 - len)) & 1) as i8;
                    let mag = lz as i8;
                    HuffEntry {
                        val: if sign != 0 { -mag } else { mag },
                        len,
                    }
                }
            }
            2 => {
                // Table 2: compact VLC [-3..+3]
                if lz == 0 {
                    HuffEntry { val: 0, len: 1 }
                } else {
                    let len = if lz + 2 < 8 { lz + 2 } else { 8 };
                    let sign = ((byte >> (8 - len)) & 1) as i8;
                    let mag = if (lz as i8) < 3 { lz as i8 } else { 3 };
                    HuffEntry {
                        val: if sign != 0 { -mag } else { mag },
                        len,
                    }
                }
            }
            _ => {
                // Table 3: signed offset [-4..+4]
                if lz == 0 {
                    HuffEntry { val: 0, len: 1 }
                } else {
                    let len = if lz + 2 < 8 { lz + 2 } else { 8 };
                    let sign = ((byte >> (8 - len)) & 1) as i8;
                    let mag = if (lz as i8) < 4 { lz as i8 } else { 4 };
                    HuffEntry {
                        val: if sign != 0 { -mag } else { mag },
                        len,
                    }
                }
            }
        };
        lut[idx] = entry;
        idx += 1;
    }
    lut
}

/// Flat Huffman LUT Table 1.
pub static MLP_HUFF_LUT_1: [HuffEntry; 256] = build_mlp_huff_lut(1);
/// Flat Huffman LUT Table 2.
pub static MLP_HUFF_LUT_2: [HuffEntry; 256] = build_mlp_huff_lut(2);
/// Flat Huffman LUT Table 3.
pub static MLP_HUFF_LUT_3: [HuffEntry; 256] = build_mlp_huff_lut(3);

/// Decodes one TrueHD/MLP residual sample using flat Huffman LUT + `lsb_bypass`.
#[inline]
pub fn decode_mlp_residual(
    r: &mut MsbBitReader<'_>,
    table_id: u8,
    lsb_bits: u8,
    huff_offset: i32,
) -> i32 {
    let msb = if table_id == 0 {
        0
    } else {
        let lut = match table_id {
            1 => &MLP_HUFF_LUT_1,
            2 => &MLP_HUFF_LUT_2,
            _ => &MLP_HUFF_LUT_3,
        };
        let peek = r.peek_bits(8).unwrap_or(0) as usize;
        let e = lut[peek & 0xFF];
        let _ = r.read_bits(e.len);
        i32::from(e.val) + huff_offset
    };

    if lsb_bits > 0 {
        let lsb = r.read_bits(lsb_bits).unwrap_or(0) as i32;
        (msb << lsb_bits) | lsb
    } else {
        msb
    }
}
