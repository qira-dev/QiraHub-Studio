//! Model manager tests: HTTP `Range` resume, fail-closed SHA-256 verification, and `--model-dir` offline mode.

use std::{
    fs,
    io::{BufRead, BufReader, Write},
    net::TcpListener,
    path::PathBuf,
    thread,
};

use qhs_cli::{
    models::{ModelRole, ModelSpec, fetch_model, resolve_models_dir},
    sha256::sha256_bytes,
};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("qhs-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn http_range_resume_and_sha256_verification() {
    let payload: Vec<u8> = (0..4096).map(|i| ((i * 31 + 7) % 251) as u8).collect();
    let expected_sha = sha256_bytes(&payload);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let payload_srv = payload.clone();
    let handle = thread::spawn(move || {
        // Expect 1 request with `Range: bytes=1024-`
        let (mut stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut range_start = 0usize;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).unwrap();
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some(rest) = line.to_ascii_lowercase().strip_prefix("range: bytes=")
                && let Some(num) = rest.trim().strip_suffix('-')
            {
                range_start = num.parse::<usize>().unwrap_or(0);
            }
        }
        assert_eq!(range_start, 1024);
        let tail = &payload_srv[range_start..];
        let hdr = format!(
            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            tail.len()
        );
        stream.write_all(hdr.as_bytes()).unwrap();
        stream.write_all(tail).unwrap();
        stream.flush().unwrap();
    });

    let dir = temp_dir("models-range");
    // Seed a partial `.part` file with the first 1024 bytes.
    let part = dir.join("test-model.gguf.part");
    fs::write(&part, &payload[..1024]).unwrap();

    let spec = ModelSpec {
        id: "test-model".to_owned(),
        filename: "test-model.gguf".to_owned(),
        url: format!("http://{addr}/test-model.gguf"),
        size_bytes: payload.len() as u64,
        sha256: expected_sha,
        role: ModelRole::AsrFast,
    };

    let final_path = fetch_model(&spec, &dir, |_, _| {}).unwrap();
    handle.join().unwrap();

    assert_eq!(fs::read(&final_path).unwrap(), payload);
    assert!(!part.exists());

    // Offline cache hit: server is gone, `--model-dir` override resolves cleanly and verifies SHA-256.
    let resolved = resolve_models_dir(Some(&dir)).unwrap();
    assert_eq!(resolved, dir);
    let cached = fetch_model(&spec, &resolved, |_, _| {}).unwrap();
    assert_eq!(cached, final_path);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sha256_mismatch_fails_closed_and_removes_part() {
    let payload = b"corrupted-model-bytes".to_vec();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let payload_srv = payload.clone();
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).unwrap();
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
        }
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload_srv.len()
        );
        stream.write_all(hdr.as_bytes()).unwrap();
        stream.write_all(&payload_srv).unwrap();
        stream.flush().unwrap();
    });

    let dir = temp_dir("models-bad-sha");
    let spec = ModelSpec {
        id: "bad-model".to_owned(),
        filename: "bad-model.gguf".to_owned(),
        url: format!("http://{addr}/bad-model.gguf"),
        size_bytes: payload.len() as u64,
        sha256: "0000000000000000000000000000000000000000000000000000000000000000".to_owned(),
        role: ModelRole::AsrFast,
    };

    let err = fetch_model(&spec, &dir, |_, _| {}).unwrap_err();
    handle.join().unwrap();

    assert!(err.to_string().contains("checksum mismatch"), "{err}");
    assert!(!dir.join("bad-model.gguf").exists());
    assert!(!dir.join("bad-model.gguf.part").exists());

    let _ = fs::remove_dir_all(&dir);
}
