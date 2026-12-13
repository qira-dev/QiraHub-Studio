//! Safe-slice `u64`-buffered MSB and LSB bitstream readers with `8 B` fast-path
//! tail guard and hardware `leading_zeros`/`trailing_zeros` Golomb/Rice decoding.

/// MSB-first bitstream reader (AC-3, E-AC-3, DTS, TrueHD, H.264/HEVC Exp-Golomb).
#[derive(Clone, Debug)]
pub struct MsbBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bits_in_buf: u8,
    total_bits: usize,
    bits_read: usize,
}

impl<'a> MsbBitReader<'a> {
    /// Creates an MSB-first reader over `data`.
    #[must_use]
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bits_in_buf: 0,
            total_bits: data.len().saturating_mul(8),
            bits_read: 0,
        }
    }

    /// Number of unread bits remaining in this reader.
    #[must_use]
    pub const fn bits_remaining(&self) -> usize {
        self.total_bits.saturating_sub(self.bits_read)
    }

    /// Refills `bit_buf` using an 8-byte fast path when `>= 8` bytes remain.
    #[inline]
    fn refill(&mut self) {
        if self.bits_in_buf >= 32 {
            return;
        }
        // 8-byte tail guard: only load a full u64 when >= 8 bytes remain in `data`.
        if self.bits_in_buf == 0 && self.data.len().saturating_sub(self.byte_pos) >= 8 {
            let chunk = u64::from_be_bytes(
                self.data[self.byte_pos..self.byte_pos + 8]
                    .try_into()
                    .unwrap_or([0; 8]),
            );
            self.bit_buf = chunk;
            self.bits_in_buf = 64;
            self.byte_pos += 8;
            return;
        }
        while self.bits_in_buf <= 56 && self.byte_pos < self.data.len() {
            let byte = u64::from(self.data[self.byte_pos]);
            self.bit_buf |= byte << (56 - self.bits_in_buf);
            self.bits_in_buf += 8;
            self.byte_pos += 1;
        }
    }

    /// Peeks up to 32 bits (`0..=32`) without advancing the stream.
    #[inline]
    pub fn peek_bits(&mut self, n: u8) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if n > 32 || usize::from(n) > self.bits_remaining() {
            return None;
        }
        self.refill();
        if self.bits_in_buf < n {
            return None;
        }
        Some((self.bit_buf >> (64 - n)) as u32)
    }

    /// Reads up to 32 bits (`0..=32`) MSB-first.
    #[inline]
    pub fn read_bits(&mut self, n: u8) -> Option<u32> {
        let val = self.peek_bits(n)?;
        if n > 0 {
            self.bit_buf = self.bit_buf.checked_shl(u32::from(n)).unwrap_or(0);
            self.bits_in_buf -= n;
            self.bits_read += usize::from(n);
        }
        Some(val)
    }

    /// Skips `n` bits. Returns `false` if fewer than `n` bits remain.
    pub fn skip_bits(&mut self, mut n: usize) -> bool {
        if n > self.bits_remaining() {
            return false;
        }
        while n > 0 {
            let step = n.min(32) as u8;
            if self.read_bits(step).is_none() {
                return false;
            }
            n -= usize::from(step);
        }
        true
    }

    /// Aligns the reader to the next byte boundary.
    pub fn byte_align(&mut self) {
        let rem = self.bits_read % 8;
        if rem != 0 {
            let _ = self.read_bits((8 - rem) as u8);
        }
    }

    /// Reads an unsigned Exp-Golomb code (`ue(v)`) using `leading_zeros`.
    pub fn read_ue_golomb(&mut self) -> Option<u32> {
        self.refill();
        let avail = self.bits_in_buf.min(self.bits_remaining().min(64) as u8);
        if avail == 0 {
            return None;
        }
        let lz = (self.bit_buf | (1u64 << 63 >> avail.min(63))).leading_zeros();
        let leading = if self.bit_buf == 0 {
            u32::from(avail)
        } else {
            self.bit_buf.leading_zeros()
        };
        if leading > 31 || (leading as usize) >= self.bits_remaining() {
            return None;
        }
        let _ = lz;
        let leading_u8 = leading as u8;
        self.skip_bits(usize::from(leading_u8) + 1);
        if leading_u8 == 0 {
            return Some(0);
        }
        let suffix = self.read_bits(leading_u8)?;
        Some(((1u32 << leading_u8) - 1) + suffix)
    }

    /// Reads a signed Exp-Golomb code (`se(v)`).
    pub fn read_se_golomb(&mut self) -> Option<i32> {
        let k = self.read_ue_golomb()?;
        let mag = k.div_ceil(2) as i32;
        if k & 1 == 1 { Some(mag) } else { Some(-mag) }
    }

    /// Creates a bounded sub-reader covering the next `bit_len` bits and advances `self`.
    pub fn sub_reader(&mut self, bit_len: usize) -> Option<MsbBitReader<'a>> {
        if bit_len > self.bits_remaining() {
            return None;
        }
        let start_bit = self.bits_read;
        let start_byte = start_bit / 8;
        let bit_offset = (start_bit % 8) as u8;
        let end_bit = start_bit + bit_len;
        let end_byte = end_bit.div_ceil(8).min(self.data.len());
        let mut sub = MsbBitReader::new(&self.data[start_byte..end_byte]);
        sub.total_bits = usize::from(bit_offset) + bit_len;
        if bit_offset > 0 {
            let _ = sub.read_bits(bit_offset);
        }
        self.skip_bits(bit_len);
        Some(sub)
    }
}

/// LSB-first bitstream reader (WMA, FLAC/Rice, Vorbis).
#[derive(Clone, Debug)]
pub struct LsbBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bits_in_buf: u8,
    total_bits: usize,
    bits_read: usize,
}

impl<'a> LsbBitReader<'a> {
    /// Creates an LSB-first reader over `data`.
    #[must_use]
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bits_in_buf: 0,
            total_bits: data.len().saturating_mul(8),
            bits_read: 0,
        }
    }

    /// Number of unread bits remaining in this reader.
    #[must_use]
    pub const fn bits_remaining(&self) -> usize {
        self.total_bits.saturating_sub(self.bits_read)
    }

    #[inline]
    fn refill(&mut self) {
        if self.bits_in_buf >= 32 {
            return;
        }
        if self.bits_in_buf == 0 && self.data.len().saturating_sub(self.byte_pos) >= 8 {
            let chunk = u64::from_le_bytes(
                self.data[self.byte_pos..self.byte_pos + 8]
                    .try_into()
                    .unwrap_or([0; 8]),
            );
            self.bit_buf = chunk;
            self.bits_in_buf = 64;
            self.byte_pos += 8;
            return;
        }
        while self.bits_in_buf <= 56 && self.byte_pos < self.data.len() {
            let byte = u64::from(self.data[self.byte_pos]);
            self.bit_buf |= byte << self.bits_in_buf;
            self.bits_in_buf += 8;
            self.byte_pos += 1;
        }
    }

    /// Peeks up to 32 bits (`0..=32`) LSB-first without advancing.
    #[inline]
    pub fn peek_bits(&mut self, n: u8) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if n > 32 || usize::from(n) > self.bits_remaining() {
            return None;
        }
        self.refill();
        if self.bits_in_buf < n {
            return None;
        }
        let mask = if n == 32 {
            u64::MAX >> 32
        } else {
            (1u64 << n) - 1
        };
        Some((self.bit_buf & mask) as u32)
    }

    /// Reads up to 32 bits (`0..=32`) LSB-first.
    #[inline]
    pub fn read_bits(&mut self, n: u8) -> Option<u32> {
        let val = self.peek_bits(n)?;
        if n > 0 {
            self.bit_buf >>= n;
            self.bits_in_buf -= n;
            self.bits_read += usize::from(n);
        }
        Some(val)
    }

    /// Skips `n` bits. Returns `false` if fewer than `n` bits remain.
    pub fn skip_bits(&mut self, mut n: usize) -> bool {
        if n > self.bits_remaining() {
            return false;
        }
        while n > 0 {
            let step = n.min(32) as u8;
            if self.read_bits(step).is_none() {
                return false;
            }
            n -= usize::from(step);
        }
        true
    }

    /// Aligns the reader to the next byte boundary.
    pub fn byte_align(&mut self) {
        let rem = self.bits_read % 8;
        if rem != 0 {
            let _ = self.read_bits((8 - rem) as u8);
        }
    }

    /// Reads a unary-coded (0-terminated, 1-prefixed or 1-terminated) Golomb-Rice value
    /// with parameter `k` using `trailing_zeros` (for `0`-run terminated by `1`).
    pub fn read_rice(&mut self, k: u8) -> Option<u32> {
        if k > 31 {
            return None;
        }
        let mut q = 0u32;
        loop {
            self.refill();
            let avail = self.bits_in_buf.min(self.bits_remaining().min(64) as u8);
            if avail == 0 {
                return None;
            }
            let tz = self.bit_buf.trailing_zeros();
            if tz < u32::from(avail) {
                let ones_pos = tz as usize;
                q = q.checked_add(ones_pos as u32)?;
                self.skip_bits(ones_pos + 1);
                break;
            }
            q = q.checked_add(u32::from(avail))?;
            self.skip_bits(usize::from(avail));
        }
        let rem = self.read_bits(k)?;
        Some((q << k) | rem)
    }

    /// Creates a bounded sub-reader covering the next `bit_len` bits and advances `self`.
    pub fn sub_reader(&mut self, bit_len: usize) -> Option<LsbBitReader<'a>> {
        if bit_len > self.bits_remaining() {
            return None;
        }
        let start_bit = self.bits_read;
        let start_byte = start_bit / 8;
        let bit_offset = (start_bit % 8) as u8;
        let end_bit = start_bit + bit_len;
        let end_byte = end_bit.div_ceil(8).min(self.data.len());
        let mut sub = LsbBitReader::new(&self.data[start_byte..end_byte]);
        sub.total_bits = usize::from(bit_offset) + bit_len;
        if bit_offset > 0 {
            let _ = sub.read_bits(bit_offset);
        }
        self.skip_bits(bit_len);
        Some(sub)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msb_reader_reads_peeks_golomb_and_subreader() {
        // 0b1_010_00101_... -> ue(0)=0, ue(2)=2 (010), ue(4)=4 (00101)
        // bits: 1 | 010 | 00101 = 1010_0010_1000_0000 = 0xA2, 0x80
        let data = [0xA2u8, 0x80, 0xFF, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77];
        let mut r = MsbBitReader::new(&data);
        assert_eq!(r.peek_bits(4), Some(0b1010));
        assert_eq!(r.read_ue_golomb(), Some(0));
        assert_eq!(r.read_ue_golomb(), Some(1));
        assert_eq!(r.read_ue_golomb(), Some(4));
        let mut sub = r.sub_reader(16).unwrap();
        assert_eq!(sub.read_bits(8), Some(0b0000_0001)); // 7 low bits of 0x80 + top 1 bit of 0xFF
        assert_eq!(sub.bits_remaining(), 8);
    }

    #[test]
    fn lsb_reader_reads_rice_and_subreader() {
        // Rice k=2: q=2 (bits: 0, 0, 1), rem=3 (bits: 1, 1) -> LSB first: 0b11_1_00 = 0x1C
        let data = [0x1Cu8, 0xAB, 0xCD, 0xEF, 0x01, 0x23, 0x45, 0x67, 0x89];
        let mut r = LsbBitReader::new(&data);
        assert_eq!(r.read_rice(2), Some((2 << 2) | 3));
        assert_eq!(r.read_bits(3), Some(0));
        let mut sub = r.sub_reader(8).unwrap();
        assert_eq!(sub.read_bits(8), Some(0xAB));
        assert_eq!(sub.read_bits(1), None);
    }
}
