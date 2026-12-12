//! Measures the Phase 2 extract path (`plan/06` section 4).
//!
//! ```sh
//! cargo run --release -p qh-media --example bench_extract -- <media>
//! cargo run --release -p qh-media --example bench_extract -- --synthetic
//! ```
//!
//! `--synthetic` writes a 60 s 16 kHz WAV and extracts it. Point the tool at
//! a real MP4 to measure a compressed decode.

use std::{io::Write, time::Instant};

use qh_media::{ExtractOptions, extract_pcm};

fn main() {
    let arg = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "--synthetic".to_owned());
    if arg == "--synthetic" {
        bench_synthetic();
    } else {
        bench_file(&arg);
    }
}

fn bench_file(media: &str) {
    let out = std::env::temp_dir().join("qhsub-bench.f32");
    let started = Instant::now();
    let pcm = extract_pcm(
        std::path::Path::new(&media),
        &out,
        &ExtractOptions::default(),
    )
    .unwrap_or_else(|err| {
        eprintln!("extract failed: {err}");
        std::process::exit(1);
    });
    let elapsed = started.elapsed().as_secs_f64();
    let seconds = pcm.samples as f64 / f64::from(pcm.sample_rate);
    println!(
        "{media}: {seconds:.1} s of audio in {elapsed:.3} s  RTF={:.4}  ({} Hz, {} samples, codec {})",
        elapsed / seconds.max(1e-9),
        pcm.sample_rate,
        pcm.samples,
        pcm.codec,
    );
}

fn bench_synthetic() {
    let dir = std::env::temp_dir().join("qhsub-bench-synthetic");
    std::fs::create_dir_all(&dir).unwrap();
    let wav = dir.join("tone.wav");
    if !wav.exists() {
        let mut file = std::io::BufWriter::new(std::fs::File::create(&wav).unwrap());
        write_wav_header(&mut file, 60, 48_000);
        for _ in 0..60 {
            for i in 0..48_000u32 {
                let t = i as f64 / 48_000.0;
                let s = (std::f64::consts::TAU * 440.0 * t).sin() * 8000.0;
                file.write_all(&(s as i16).to_le_bytes()).unwrap();
            }
        }
        file.flush().unwrap();
    }
    bench_file(wav.to_str().unwrap());
}

fn write_wav_header(file: &mut impl std::io::Write, seconds: u32, rate: u32) {
    let data_len = seconds * rate * 2;
    file.write_all(b"RIFF").unwrap();
    file.write_all(&(36 + data_len).to_le_bytes()).unwrap();
    file.write_all(b"WAVEfmt ").unwrap();
    file.write_all(&16u32.to_le_bytes()).unwrap();
    file.write_all(&1u16.to_le_bytes()).unwrap();
    file.write_all(&1u16.to_le_bytes()).unwrap();
    file.write_all(&rate.to_le_bytes()).unwrap();
    file.write_all(&(rate * 2).to_le_bytes()).unwrap();
    file.write_all(&2u16.to_le_bytes()).unwrap();
    file.write_all(&16u16.to_le_bytes()).unwrap();
    file.write_all(b"data").unwrap();
    file.write_all(&data_len.to_le_bytes()).unwrap();
}
