//! Pure-Rust GGUF v3 Parser & Streaming Tensor Loader (`plan/03`, section 3).
//!
//! Supports `#![forbid(unsafe_code)]` via bounded `File` seek/read or in-memory
//! byte slices, extracting `WhisperConfig` metadata and reading `F32`, `F16`,
//! `Q8_0`, `Q4_0`, and `Q4_K` tensors using `qhs-asm-kernels`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;

use qhs_asm_kernels::{
    BlockQ4_0, BlockQ4_K, BlockQ8_0, QK4_0, QK4_K, QK8_0, dequantize_q4_0, dequantize_q4_k,
    dequantize_q8_0, f16_to_f32,
};

use crate::error::{AsrError, Result};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION_3: u32 = 3;
const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_STRING_LEN: usize = 16 * 1024 * 1024;
const MAX_ARRAY_LEN: usize = 1_000_000;
const MAX_KV_COUNT: u64 = 100_000;
const MAX_TENSOR_COUNT: u64 = 100_000;
const MAX_VALUE_DEPTH: usize = 16;

/// Supported GGML tensor storage formats in Whisper GGUF models.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q4_K = 12,
}

impl GgmlType {
    fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4_K),
            other => Err(AsrError::InvalidGguf(format!(
                "unsupported GGML tensor type {other}"
            ))),
        }
    }

    /// Number of elements per block and byte size of each block.
    #[must_use]
    pub const fn block_layout(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 => (1, 2),
            Self::Q4_0 => (QK4_0, std::mem::size_of::<BlockQ4_0>()),
            Self::Q8_0 => (QK8_0, std::mem::size_of::<BlockQ8_0>()),
            Self::Q4_K => (QK4_K, std::mem::size_of::<BlockQ4_K>()),
        }
    }
}

/// Parsed GGUF metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    #[must_use]
    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            Self::U8(v) => Some(v as usize),
            Self::U16(v) => Some(v as usize),
            Self::U32(v) => Some(v as usize),
            Self::U64(v) => usize::try_from(v).ok(),
            Self::I32(v) if v >= 0 => Some(v as usize),
            Self::I64(v) if v >= 0 => usize::try_from(v).ok(),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Descriptor for one tensor inside a GGUF v3 file.
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Byte offset relative to `data_offset`.
    pub offset: u64,
    /// Total element count.
    pub n_elems: usize,
    /// Exact byte size in the GGUF data section.
    pub byte_len: usize,
}

/// Whisper architecture dimensions parsed from GGUF metadata.
#[derive(Debug, Clone)]
pub struct WhisperConfig {
    pub n_mels: usize,
    pub n_audio_ctx: usize,
    pub n_audio_state: usize,
    pub n_audio_head: usize,
    pub n_audio_layer: usize,
    pub n_text_ctx: usize,
    pub n_text_state: usize,
    pub n_text_head: usize,
    pub n_text_layer: usize,
    pub n_vocab: usize,
    /// `(decoder_layer, head)` pairs used for DTW cross-attention alignment.
    pub alignment_heads: Vec<(usize, usize)>,
}

impl WhisperConfig {
    /// Extracts Whisper hyperparameters from GGUF KV metadata, falling back to
    /// `whisper-large-v3-turbo` defaults when optional keys are omitted.
    pub fn from_metadata(meta: &HashMap<String, GgufValue>) -> Result<Self> {
        let get_u = |keys: &[&str], default: usize| -> usize {
            keys.iter()
                .find_map(|k| meta.get(*k).and_then(GgufValue::as_usize))
                .unwrap_or(default)
        };

        let n_mels = get_u(&["whisper.mel_bins", "whisper.n_mels"], 128);
        if n_mels != 80 && n_mels != 128 {
            return Err(AsrError::InvalidGguf(format!(
                "unsupported whisper n_mels={n_mels} (expected 80 or 128)"
            )));
        }

        let n_audio_ctx = get_u(&["whisper.audio_ctx", "whisper.n_audio_ctx"], 1500);
        let n_audio_state = get_u(&["whisper.audio_state", "whisper.n_audio_state"], 1280);
        let n_audio_head = get_u(&["whisper.audio_head", "whisper.n_audio_head"], 20);
        let n_audio_layer = get_u(&["whisper.audio_layer", "whisper.n_audio_layer"], 32);
        let n_text_ctx = get_u(&["whisper.text_ctx", "whisper.n_text_ctx"], 448);
        let n_text_state = get_u(&["whisper.text_state", "whisper.n_text_state"], 1280);
        let n_text_head = get_u(&["whisper.text_head", "whisper.n_text_head"], 20);
        let n_text_layer = get_u(&["whisper.text_layer", "whisper.n_text_layer"], 4);
        let n_vocab = get_u(&["whisper.vocab_size", "whisper.n_vocab"], 51_866);

        let mut alignment_heads = Vec::new();
        if let Some(GgufValue::Array(arr)) = meta.get("whisper.alignment_heads") {
            for pair in arr {
                if let GgufValue::Array(coords) = pair
                    && coords.len() == 2
                    && let (Some(l), Some(h)) = (coords[0].as_usize(), coords[1].as_usize())
                {
                    alignment_heads.push((l, h));
                }
            }
        }
        if alignment_heads.is_empty() {
            // Default to all heads in the final decoder layer.
            let last = n_text_layer.saturating_sub(1);
            for h in 0..n_text_head {
                alignment_heads.push((last, h));
            }
        }

        Ok(Self {
            n_mels,
            n_audio_ctx,
            n_audio_state,
            n_audio_head,
            n_audio_layer,
            n_text_ctx,
            n_text_state,
            n_text_head,
            n_text_layer,
            n_vocab,
            alignment_heads,
        })
    }
}

enum Storage {
    Memory(Vec<u8>),
    File(Mutex<File>),
}

/// Pure-Rust GGUF v3 file handle supporting streaming tensor reads.
pub struct GgufFile {
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub config: WhisperConfig,
    pub data_offset: u64,
    storage: Storage,
}

impl GgufFile {
    /// Opens a GGUF v3 model file from disk (headers/metadata only; tensor payloads read on demand).
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let (metadata, tensors, data_offset) = parse_gguf_header(&mut file)?;
        let config = WhisperConfig::from_metadata(&metadata)?;
        Ok(Self {
            metadata,
            tensors,
            config,
            data_offset,
            storage: Storage::File(Mutex::new(file)),
        })
    }

    /// Parses a GGUF v3 model from an in-memory byte buffer (ideal for tests and embedded weights).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let mut cursor = Cursor::new(&bytes);
        let (metadata, tensors, data_offset) = parse_gguf_header(&mut cursor)?;
        let config = WhisperConfig::from_metadata(&metadata)?;
        Ok(Self {
            metadata,
            tensors,
            config,
            data_offset,
            storage: Storage::Memory(bytes),
        })
    }

    /// Extracts tokenizer vocabulary strings if present in `tokenizer.ggml.tokens`.
    pub fn tokenizer_vocab(&self) -> Result<Vec<String>> {
        let Some(GgufValue::Array(arr)) = self.metadata.get("tokenizer.ggml.tokens") else {
            return Err(AsrError::MissingModelComponent(
                "tokenizer.ggml.tokens".to_owned(),
            ));
        };
        let mut vocab = Vec::with_capacity(arr.len());
        for v in arr {
            let s = v.as_str().ok_or_else(|| {
                AsrError::InvalidGguf("non-string entry in tokenizer.ggml.tokens".to_owned())
            })?;
            vocab.push(s.to_owned());
        }
        Ok(vocab)
    }

    /// Reads raw bytes of a named tensor.
    pub fn read_tensor_bytes(&self, name: &str) -> Result<(&GgufTensorInfo, Vec<u8>)> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| AsrError::MissingModelComponent(name.to_owned()))?;
        let start = self
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| AsrError::InvalidGguf("tensor offset overflow".to_owned()))?;
        let mut buf = vec![0u8; info.byte_len];
        match &self.storage {
            Storage::Memory(bytes) => {
                let s = usize::try_from(start)
                    .map_err(|_| AsrError::InvalidGguf("offset exceeds usize".to_owned()))?;
                let e = s
                    .checked_add(info.byte_len)
                    .ok_or_else(|| AsrError::InvalidGguf("tensor end overflow".to_owned()))?;
                let slice = bytes.get(s..e).ok_or_else(|| {
                    AsrError::InvalidGguf(format!("tensor `{name}` extends past EOF"))
                })?;
                buf.copy_from_slice(slice);
            }
            Storage::File(mtx) => {
                let mut f = mtx
                    .lock()
                    .map_err(|_| AsrError::InvalidGguf("file mutex poisoned".to_owned()))?;
                f.seek(SeekFrom::Start(start))?;
                f.read_exact(&mut buf)?;
            }
        }
        Ok((info, buf))
    }

    /// Reads and dequantizes a named tensor into `Vec<f32>`.
    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (info, raw) = self.read_tensor_bytes(name)?;
        let mut out = vec![0.0f32; info.n_elems];
        match info.ty {
            GgmlType::F32 => {
                for (i, &chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
                    out[i] = f32::from_le_bytes(chunk);
                }
            }
            GgmlType::F16 => {
                for (i, &chunk) in raw.as_chunks::<2>().0.iter().enumerate() {
                    out[i] = f16_to_f32(u16::from_le_bytes(chunk));
                }
            }
            GgmlType::Q8_0 => {
                let blocks = parse_q8_0_blocks(&raw)?;
                dequantize_q8_0(&blocks, &mut out);
            }
            GgmlType::Q4_0 => {
                let blocks = parse_q4_0_blocks(&raw)?;
                dequantize_q4_0(&blocks, &mut out);
            }
            GgmlType::Q4_K => {
                let blocks = parse_q4_k_blocks(&raw)?;
                dequantize_q4_k(&blocks, &mut out);
            }
        }
        Ok(out)
    }

    /// Reads a tensor as `BlockQ8_0` blocks (validating `GgmlType::Q8_0`).
    pub fn read_tensor_q8_0(&self, name: &str) -> Result<Vec<BlockQ8_0>> {
        let (info, raw) = self.read_tensor_bytes(name)?;
        if info.ty != GgmlType::Q8_0 {
            return Err(AsrError::InvalidGguf(format!(
                "tensor `{name}` is {:?}, expected Q8_0",
                info.ty
            )));
        }
        parse_q8_0_blocks(&raw)
    }

    /// Reads a tensor as `BlockQ4_K` blocks (validating `GgmlType::Q4_K`).
    pub fn read_tensor_q4_k(&self, name: &str) -> Result<Vec<BlockQ4_K>> {
        let (info, raw) = self.read_tensor_bytes(name)?;
        if info.ty != GgmlType::Q4_K {
            return Err(AsrError::InvalidGguf(format!(
                "tensor `{name}` is {:?}, expected Q4_K",
                info.ty
            )));
        }
        parse_q4_k_blocks(&raw)
    }
}

fn parse_q8_0_blocks(raw: &[u8]) -> Result<Vec<BlockQ8_0>> {
    const B: usize = std::mem::size_of::<BlockQ8_0>();
    if !raw.len().is_multiple_of(B) {
        return Err(AsrError::InvalidGguf("misaligned Q8_0 tensor".to_owned()));
    }
    let mut blocks = Vec::with_capacity(raw.len() / B);
    for &c in raw.as_chunks::<B>().0 {
        let d = u16::from_le_bytes([c[0], c[1]]);
        let mut qs = [0i8; QK8_0];
        for (i, &b) in c[2..34].iter().enumerate() {
            qs[i] = b as i8;
        }
        blocks.push(BlockQ8_0 { d, qs });
    }
    Ok(blocks)
}

fn parse_q4_0_blocks(raw: &[u8]) -> Result<Vec<BlockQ4_0>> {
    const B: usize = std::mem::size_of::<BlockQ4_0>();
    if !raw.len().is_multiple_of(B) {
        return Err(AsrError::InvalidGguf("misaligned Q4_0 tensor".to_owned()));
    }
    let mut blocks = Vec::with_capacity(raw.len() / B);
    for &c in raw.as_chunks::<B>().0 {
        let d = u16::from_le_bytes([c[0], c[1]]);
        let mut qs = [0u8; QK4_0 / 2];
        qs.copy_from_slice(&c[2..18]);
        blocks.push(BlockQ4_0 { d, qs });
    }
    Ok(blocks)
}

fn parse_q4_k_blocks(raw: &[u8]) -> Result<Vec<BlockQ4_K>> {
    const B: usize = std::mem::size_of::<BlockQ4_K>();
    if !raw.len().is_multiple_of(B) {
        return Err(AsrError::InvalidGguf("misaligned Q4_K tensor".to_owned()));
    }
    let mut blocks = Vec::with_capacity(raw.len() / B);
    for &c in raw.as_chunks::<B>().0 {
        let d = u16::from_le_bytes([c[0], c[1]]);
        let dmin = u16::from_le_bytes([c[2], c[3]]);
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&c[4..16]);
        let mut qs = [0u8; QK4_K / 2];
        qs.copy_from_slice(&c[16..144]);
        blocks.push(BlockQ4_K {
            d,
            dmin,
            scales,
            qs,
        });
    }
    Ok(blocks)
}

type ParsedGgufHeader = (
    HashMap<String, GgufValue>,
    HashMap<String, GgufTensorInfo>,
    u64,
);

fn parse_gguf_header<R: Read + Seek>(r: &mut R) -> Result<ParsedGgufHeader> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(AsrError::InvalidGguf("bad GGUF magic".to_owned()));
    }
    let version = read_u32(r)?;
    if version != GGUF_VERSION_3 {
        return Err(AsrError::InvalidGguf(format!(
            "unsupported GGUF version {version}"
        )));
    }
    let tensor_count = read_u64(r)?;
    let kv_count = read_u64(r)?;
    if tensor_count > MAX_TENSOR_COUNT || kv_count > MAX_KV_COUNT {
        return Err(AsrError::InvalidGguf(
            "GGUF tensor/kv count exceeds safety cap".to_owned(),
        ));
    }

    let mut metadata = HashMap::with_capacity(kv_count as usize);
    for _ in 0..kv_count {
        let k = read_string(r)?;
        let ty = read_u32(r)?;
        let val = read_value(r, ty)?;
        metadata.insert(k, val);
    }

    let mut tensors = HashMap::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = read_string(r)?;
        let n_dims = read_u32(r)? as usize;
        if n_dims == 0 || n_dims > 4 {
            return Err(AsrError::InvalidGguf(format!(
                "invalid n_dims={n_dims} for `{name}`"
            )));
        }
        let mut dims = Vec::with_capacity(n_dims);
        let mut n_elems_u64 = 1u64;
        for _ in 0..n_dims {
            let d = read_u64(r)?;
            dims.push(d);
            n_elems_u64 = n_elems_u64
                .checked_mul(d)
                .ok_or_else(|| AsrError::InvalidGguf("tensor element overflow".to_owned()))?;
        }
        let ty = GgmlType::from_u32(read_u32(r)?)?;
        let offset = read_u64(r)?;
        let n_elems = usize::try_from(n_elems_u64)
            .map_err(|_| AsrError::InvalidGguf("n_elems exceeds usize".to_owned()))?;
        let (blk_elems, blk_bytes) = ty.block_layout();
        if !n_elems.is_multiple_of(blk_elems) {
            return Err(AsrError::InvalidGguf(format!(
                "tensor `{name}` element count {n_elems} not divisible by block size {blk_elems}"
            )));
        }
        let byte_len = (n_elems / blk_elems)
            .checked_mul(blk_bytes)
            .ok_or_else(|| AsrError::InvalidGguf("tensor byte_len overflow".to_owned()))?;
        tensors.insert(
            name.clone(),
            GgufTensorInfo {
                name,
                dims,
                ty,
                offset,
                n_elems,
                byte_len,
            },
        );
    }

    let alignment = metadata
        .get("general.alignment")
        .and_then(GgufValue::as_usize)
        .map(|v| v as u64)
        .filter(|&v| v > 0 && v.is_power_of_two())
        .unwrap_or(DEFAULT_ALIGNMENT);

    let pos = r.stream_position()?;
    let data_offset = pos.div_ceil(alignment) * alignment;
    Ok((metadata, tensors, data_offset))
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}
fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_string<R: Read>(r: &mut R) -> Result<String> {
    let len = usize::try_from(read_u64(r)?)
        .map_err(|_| AsrError::InvalidGguf("string len overflow".to_owned()))?;
    if len > MAX_STRING_LEN {
        return Err(AsrError::InvalidGguf("GGUF string exceeds cap".to_owned()));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| AsrError::InvalidGguf(format!("invalid utf-8: {e}")))
}

fn read_value<R: Read>(r: &mut R, ty: u32) -> Result<GgufValue> {
    read_value_depth(r, ty, 0)
}

fn read_value_depth<R: Read>(r: &mut R, ty: u32, depth: usize) -> Result<GgufValue> {
    if depth > MAX_VALUE_DEPTH {
        return Err(AsrError::InvalidGguf(
            "GGUF metadata array nesting exceeds safety cap".to_owned(),
        ));
    }
    match ty {
        0 => Ok(GgufValue::U8(read_u8(r)?)),
        1 => Ok(GgufValue::I8(read_u8(r)? as i8)),
        2 => Ok(GgufValue::U16(read_u16(r)?)),
        3 => Ok(GgufValue::I16(read_u16(r)? as i16)),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_u32(r)? as i32)),
        6 => Ok(GgufValue::F32(f32::from_bits(read_u32(r)?))),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::Str(read_string(r)?)),
        9 => {
            let elem_ty = read_u32(r)?;
            let len = usize::try_from(read_u64(r)?)
                .map_err(|_| AsrError::InvalidGguf("array len overflow".to_owned()))?;
            if len > MAX_ARRAY_LEN {
                return Err(AsrError::InvalidGguf("GGUF array exceeds cap".to_owned()));
            }
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                out.push(read_value_depth(r, elem_ty, depth + 1)?);
            }
            Ok(GgufValue::Array(out))
        }
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_u64(r)? as i64)),
        12 => Ok(GgufValue::F64(f64::from_bits(read_u64(r)?))),
        other => Err(AsrError::InvalidGguf(format!(
            "unknown GGUF metadata type {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parses_synthetic_gguf_v3_and_reads_f32_tensor() {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 kv
        push_str(&mut buf, "whisper.mel_bins");
        buf.extend_from_slice(&4u32.to_le_bytes()); // u32
        buf.extend_from_slice(&128u32.to_le_bytes());

        // Tensor: "w" [4] F32 offset 0
        push_str(&mut buf, "w");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Pad to 32-byte alignment
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        for v in [1.0f32, -2.5, 3.25, 4.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let gguf = GgufFile::from_bytes(buf).unwrap();
        assert_eq!(gguf.config.n_mels, 128);
        assert_eq!(
            gguf.read_tensor_f32("w").unwrap(),
            vec![1.0, -2.5, 3.25, 4.0]
        );
    }

    #[test]
    fn rejects_deeply_nested_gguf_arrays() {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 kv
        push_str(&mut buf, "nested");
        for _ in 0..=MAX_VALUE_DEPTH + 1 {
            buf.extend_from_slice(&9u32.to_le_bytes()); // array
            buf.extend_from_slice(&9u32.to_le_bytes()); // elem_ty = array
            buf.extend_from_slice(&1u64.to_le_bytes()); // len = 1
        }
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        assert!(GgufFile::from_bytes(buf).is_err());
    }
}
