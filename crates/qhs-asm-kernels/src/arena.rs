//! 64-byte aligned buffers, zero-alloc scratch arena, RAII denormal guard,
//! and branchless IEEE-754 subnormal/NaN/Inf sanitization.

/// 64-byte cache-line aligned storage unit for `f32` slices.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
struct AlignedBlock([f32; 16]);

/// A 64-byte aligned `f32` buffer suitable for SIMD loads/stores.
#[derive(Clone, Debug)]
pub struct AlignedBuffer {
    blocks: Vec<AlignedBlock>,
    len: usize,
}

impl AlignedBuffer {
    /// Allocates a zeroed 64-byte aligned buffer of `len` `f32` elements.
    #[must_use]
    pub fn zeroed(len: usize) -> Self {
        let num_blocks = len.div_ceil(16);
        Self {
            blocks: vec![AlignedBlock([0.0; 16]); num_blocks],
            len,
        }
    }

    /// Ensures the buffer has at least `len` elements, zero-initializing new capacity.
    pub fn resize(&mut self, len: usize) {
        let num_blocks = len.div_ceil(16);
        if num_blocks > self.blocks.len() {
            self.blocks.resize(num_blocks, AlignedBlock([0.0; 16]));
        }
        self.len = len;
    }

    /// Logical length in `f32` elements.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if `len == 0`.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the active slice (guaranteed 64-byte aligned when non-empty).
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        if self.len == 0 {
            return &[];
        }
        let ptr = self.blocks.as_ptr().cast::<f32>();
        // SAFETY: `self.blocks` holds `ceil(len / 16) * 16 >= len` contiguous `f32`s.
        unsafe { core::slice::from_raw_parts(ptr, self.len) }
    }

    /// Returns a mutable view of the active slice (64-byte aligned when non-empty).
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        if self.len == 0 {
            return &mut [];
        }
        let ptr = self.blocks.as_mut_ptr().cast::<f32>();
        // SAFETY: `self.blocks` holds `ceil(len / 16) * 16 >= len` contiguous `f32`s.
        unsafe { core::slice::from_raw_parts_mut(ptr, self.len) }
    }
}

/// Pre-allocated bump scratch arena for hot decode/DSP loops (zero heap allocations on reuse).
#[derive(Clone, Debug)]
pub struct ArenaBuffer {
    buf: AlignedBuffer,
    cursor: usize,
}

impl ArenaBuffer {
    /// Creates an arena with capacity for `capacity_f32` `f32` elements.
    #[must_use]
    pub fn with_capacity(capacity_f32: usize) -> Self {
        Self {
            buf: AlignedBuffer::zeroed(capacity_f32),
            cursor: 0,
        }
    }

    /// Resets the bump cursor to `0` without freeing memory.
    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    /// Allocates a 64-byte aligned `&mut [f32]` of `len` elements from the arena,
    /// zeroing the returned slice.
    ///
    /// # Panics
    /// Panics if `len` exceeds remaining arena capacity.
    pub fn alloc_zeroed(&mut self, len: usize) -> &mut [f32] {
        let aligned_start = (self.cursor + 15) & !15;
        let end = aligned_start.checked_add(len).expect("arena overflow");
        assert!(
            end <= self.buf.len(),
            "ArenaBuffer capacity exceeded: need {end}, have {}",
            self.buf.len()
        );
        self.cursor = end;
        let slice = &mut self.buf.as_mut_slice()[aligned_start..end];
        slice.fill(0.0);
        slice
    }
}

/// RAII guard that enables Flush-to-Zero (FTZ) and Denormals-Are-Zero (DAZ)
/// on the current thread and restores the previous control register on [`Drop`].
pub struct DenormalGuard {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    saved: u32,
}

impl DenormalGuard {
    /// Enables hardware denormal flushing for the lifetime of the guard.
    #[must_use]
    pub fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let mut saved = 0u32;
            // SAFETY: SSE is baseline on x86_64; `stmxcsr`/`ldmxcsr` only touch
            // thread-local MXCSR state, restored in `Drop`.
            unsafe {
                core::arch::asm!("stmxcsr [{}]", in(reg) &mut saved, options(nostack));
                let updated = saved | (1 << 15) | (1 << 6);
                core::arch::asm!("ldmxcsr [{}]", in(reg) &updated, options(nostack));
            }
            Self { saved }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let saved: u64;
            // SAFETY: Reading and writing thread-local `fpcr` on aarch64.
            unsafe {
                core::arch::asm!("mrs {}, fpcr", out(reg) saved, options(nomem, nostack));
                let fz = saved | (1u64 << 24);
                core::arch::asm!("msr fpcr, {}", in(reg) fz, options(nomem, nostack));
            }
            Self {
                saved: saved as u32,
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self {}
        }
    }
}

impl Default for DenormalGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for DenormalGuard {
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: Restores the thread-local MXCSR saved in `DenormalGuard::new`.
            unsafe {
                core::arch::asm!("ldmxcsr [{}]", in(reg) &self.saved, options(nostack));
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let val = u64::from(self.saved);
            // SAFETY: Restores the thread-local `fpcr` saved in `DenormalGuard::new`.
            unsafe {
                core::arch::asm!("msr fpcr, {}", in(reg) val, options(nomem, nostack));
            }
        }
    }
}

/// Branchless bitwise sanitizer: replaces subnormals, `-0.0`, `NaN`, and `+/-Inf` with `+0.0`.
pub fn flush_denormals_and_sanitize(buf: &mut [f32]) {
    for x in buf.iter_mut() {
        let bits = x.to_bits();
        let exp = bits & 0x7F80_0000;
        let is_normal = (exp != 0) & (exp != 0x7F80_0000);
        let mask = 0u32.wrapping_sub(u32::from(is_normal));
        *x = f32::from_bits(bits & mask);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_buffer_is_64_byte_aligned() {
        let buf = AlignedBuffer::zeroed(130);
        assert_eq!(buf.as_slice().as_ptr() as usize % 64, 0);
        assert_eq!(buf.len(), 130);
    }

    #[test]
    fn arena_allocates_aligned_slices_and_resets() {
        let mut arena = ArenaBuffer::with_capacity(128);
        let s1 = arena.alloc_zeroed(17);
        assert_eq!(s1.as_ptr() as usize % 64, 0);
        s1[0] = 42.0;
        let s2 = arena.alloc_zeroed(32);
        assert_eq!(s2.as_ptr() as usize % 64, 0);
        arena.reset();
        let s3 = arena.alloc_zeroed(17);
        assert_eq!(s3[0], 0.0);
    }

    #[test]
    fn sanitize_flushes_subnormals_nans_and_infs() {
        let mut v = [
            1.5f32,
            -2.25,
            f32::from_bits(1),           // smallest positive subnormal
            f32::from_bits(0x8000_0001), // negative subnormal
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
        ];
        flush_denormals_and_sanitize(&mut v);
        assert_eq!(v[0], 1.5);
        assert_eq!(v[1], -2.25);
        for x in &v[2..] {
            assert_eq!(x.to_bits(), 0);
        }
    }

    #[test]
    fn denormal_guard_restores_state_on_drop() {
        #[cfg(target_arch = "x86_64")]
        let read_mxcsr = || {
            let mut v = 0u32;
            // SAFETY: `stmxcsr` reads thread-local MXCSR on x86_64.
            unsafe { core::arch::asm!("stmxcsr [{}]", in(reg) &mut v, options(nostack)) };
            v
        };
        #[cfg(target_arch = "x86_64")]
        let before = read_mxcsr();
        {
            let _g = DenormalGuard::new();
        }
        #[cfg(target_arch = "x86_64")]
        let after = read_mxcsr();
        #[cfg(target_arch = "x86_64")]
        assert_eq!(before, after);
    }
}
