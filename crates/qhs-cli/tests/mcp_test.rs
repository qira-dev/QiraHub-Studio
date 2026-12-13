//! MCP Server, Control-Plane Latency (<=50ms under 100% CPU load),
//! HTTP Bearer/Origin security, Hooks, and Inline-Tag Translation tests.

use std::{
    fs,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Instant,
};

use qhs_cli::{
    hooks::{HookMode, run_hook},
    mcp::{McpServer, tool_schemas},
    runner::{JobRecord, JobStage, JobStatus, translate_subtitle_file, write_job_record},
};
use qhs_core::NllbLangCode;
use qhs_subtitle::SubtitleFormat;
use qhs_translate::TextTranslator;
use serde_json::{Value, json};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("qhs-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn mcp_schemas_resources_and_control_plane_latency_under_cpu_load() {
    let cache_dir = temp_dir("mcp-latency");
    let model_dir = temp_dir("mcp-models");
    let server = McpServer::new(Some(model_dir.clone()), Some(cache_dir.clone()));

    // Verify all 10 tools enforce `additionalProperties: false` and explicit `required` arrays.
    let schemas = tool_schemas();
    assert_eq!(schemas.len(), 10);
    for tool in &schemas {
        assert_eq!(tool["inputSchema"]["additionalProperties"], json!(false));
        assert!(tool["inputSchema"]["required"].is_array());
    }

    // Verify `initialize` reports version 2.0.0, `prompts/list` has 8 commands.
    let init = server
        .handle_json_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
        .unwrap();
    assert_eq!(init["result"]["serverInfo"]["name"], json!("qhs-mcp"));
    assert_eq!(init["result"]["serverInfo"]["version"], json!("2.0.0"));

    let prompts = server
        .handle_json_line(r#"{"jsonrpc":"2.0","id":10,"method":"prompts/list","params":{}}"#)
        .unwrap();
    let prompt_arr = prompts["result"]["prompts"].as_array().unwrap();
    assert_eq!(prompt_arr.len(), 8);
    for expected in [
        "sub",
        "sub-dual",
        "sub-translate",
        "sub-status",
        "probe",
        "dub",
        "dub-ai",
        "remux",
    ] {
        assert!(
            prompt_arr.iter().any(|p| p["name"] == json!(expected)),
            "missing prompt `{expected}`"
        );
    }

    // Schema violation (-32602) vs domain error (isError: true + ERR_*)
    let bad_schema = server
        .handle_json_line(
            r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"media_probe","arguments":{"unknown_key":1}}}"#,
        )
        .unwrap();
    assert_eq!(bad_schema["error"]["code"], json!(-32602));

    let missing_file = server
        .handle_json_line(
            r#"{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"media_probe","arguments":{"input_path":"/nonexistent/qhs_missing_file.mp4"}}}"#,
        )
        .unwrap();
    assert_eq!(missing_file["result"]["isError"], json!(true));
    assert_eq!(
        missing_file["result"]["structuredContent"]["error_code"],
        json!("ERR_FILE_NOT_FOUND")
    );

    let langs_res = server
        .handle_json_line(
            r#"{"jsonrpc":"2.0","id":2,"method":"resources/read","params":{"uri":"sub://languages"}}"#,
        )
        .unwrap();
    let langs_text = langs_res["result"]["contents"][0]["text"].as_str().unwrap();
    let langs_arr: Vec<Value> = serde_json::from_str(langs_text).unwrap();
    assert_eq!(langs_arr.len(), 202);

    // Seed a job record in cache_dir to test `sub_status` latency under 100% 4-core load.
    let job_id = "0".repeat(64);
    let job_dir = cache_dir.join("qhs").join("jobs").join(&job_id);
    write_job_record(
        &job_dir,
        &JobRecord {
            job_id: job_id.clone(),
            video_path: PathBuf::from("dummy.mp4"),
            status: JobStatus::Running,
            stage: JobStage::Asr,
            progress_pct: 42.5,
            eta_secs: Some(12.0),
            audit_passed: false,
            output_files: Vec::new(),
            cue_counts: Default::default(),
            detected_langs: vec!["en".to_owned()],
            rtf: None,
            sample_cues: Vec::new(),
            error: None,
        },
    )
    .unwrap();

    // Saturate 4 worker threads with busy CPU work while measuring `sub_status`.
    let stop = Arc::new(AtomicBool::new(false));
    let mut burners = Vec::new();
    for _ in 0..4 {
        let s = Arc::clone(&stop);
        burners.push(thread::spawn(move || {
            let mut acc = 1u64;
            while !s.load(Ordering::Relaxed) {
                acc = acc.wrapping_mul(6364136223846793005).wrapping_add(1);
            }
            acc
        }));
    }

    let mut max_ms = 0u128;
    for i in 0..10 {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 100 + i,
            "method": "tools/call",
            "params": {
                "name": "sub_status",
                "arguments": { "job_id": job_id }
            }
        })
        .to_string();
        let t0 = Instant::now();
        let resp = server.handle_json_line(&req).unwrap();
        let elapsed = t0.elapsed().as_millis();
        max_ms = max_ms.max(elapsed);
        assert_eq!(
            resp["result"]["structuredContent"]["status"],
            json!("running")
        );
    }

    stop.store(true, Ordering::Relaxed);
    for b in burners {
        let _ = b.join();
    }
    assert!(
        max_ms <= 50,
        "sub_status control-plane latency exceeded 50ms under 4-core load: {max_ms}ms"
    );

    let _ = fs::remove_dir_all(&cache_dir);
    let _ = fs::remove_dir_all(&model_dir);
}

#[test]
fn mcp_http_enforces_bearer_token_and_origin_guard() {
    let cache_dir = temp_dir("mcp-http");
    let server = Arc::new(McpServer::new(None, Some(cache_dir.clone())));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let token = "secret-test-token-123";

    let srv = Arc::clone(&server);
    let handle = thread::spawn(move || {
        for _ in 0..5 {
            let (stream, _) = listener.accept().unwrap();
            srv.handle_http_connection(stream, token).unwrap();
        }
    });

    // 1. Wrong Origin -> 403 Forbidden
    let resp1 = send_http(
        addr,
        "POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.attacker\r\nAuthorization: Bearer secret-test-token-123\r\nContent-Length: 2\r\n\r\n{}",
    );
    assert!(resp1.starts_with("HTTP/1.1 403"), "{resp1}");

    // 1b. Spoofed localhost-prefix Origin -> 403 Forbidden
    let resp1b = send_http(
        addr,
        "POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost.evil.com\r\nAuthorization: Bearer secret-test-token-123\r\nContent-Length: 2\r\n\r\n{}",
    );
    assert!(resp1b.starts_with("HTTP/1.1 403"), "{resp1b}");

    // 2. Missing/Wrong Bearer -> 401 Unauthorized
    let resp2 = send_http(
        addr,
        "POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.0.0.1\r\nAuthorization: Bearer wrong\r\nContent-Length: 2\r\n\r\n{}",
    );
    assert!(resp2.starts_with("HTTP/1.1 401"), "{resp2}");

    // 3. Valid Bearer + Loopback Origin -> 200 OK
    let body = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
    let req3 = format!(
        "POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.0.0.1:3000\r\nAuthorization: Bearer {token}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let resp3 = send_http(addr, &req3);
    assert!(resp3.starts_with("HTTP/1.1 200"), "{resp3}");
    assert!(resp3.contains(r#""id":1"#), "{resp3}");

    // 4. Body > 1 MiB -> 413 Payload Too Large
    let req4 = format!(
        "POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.0.0.1:3000\r\nAuthorization: Bearer {token}\r\nContent-Length: 1048577\r\n\r\n"
    );
    let resp4 = send_http(addr, &req4);
    assert!(resp4.starts_with("HTTP/1.1 413"), "{resp4}");

    handle.join().unwrap();
    let _ = fs::remove_dir_all(&cache_dir);
}

fn send_http(addr: std::net::SocketAddr, req: &str) -> String {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.write_all(req.as_bytes()).unwrap();
    stream.flush().unwrap();
    let mut out = String::new();
    stream.read_to_string(&mut out).unwrap();
    out
}

#[test]
fn hooks_and_inline_tag_translation_work() {
    let dir = temp_dir("hooks-tr");
    let srt_in = dir.join("sample.srt");
    fs::write(
        &srt_in,
        "1\n00:00:01,000 --> 00:00:03,000\n{\\an8}<i>Hello</i> <b>world</b>!\n\n",
    )
    .unwrap();

    struct MockTranslator;
    impl TextTranslator for MockTranslator {
        fn translate(
            &self,
            text: &str,
            _src: NllbLangCode,
            _dst: NllbLangCode,
        ) -> qhs_translate::Result<String> {
            Ok(text.replace("Hello", "ওহে").replace("world", "পৃথিবী"))
        }
    }

    let written = translate_subtitle_file(
        &srt_in,
        &[NllbLangCode::from_tag("ben_Beng").unwrap()],
        &[SubtitleFormat::Srt],
        &MockTranslator,
        NllbLangCode::from_tag("eng_Latn").unwrap(),
        false,
        None,
    )
    .unwrap();
    assert_eq!(written.len(), 1);
    let tr_srt = fs::read_to_string(&written[0]).unwrap();
    assert!(
        tr_srt.contains("{\\an8}<i>ওহে</i> <b>পৃথিবী</b>!"),
        "{tr_srt}"
    );

    // Native Rust hooks
    let pre_ok = run_hook(
        HookMode::Pre,
        Some(&json!({ "video_path": srt_in }).to_string()),
    )
    .unwrap();
    assert!(pre_ok.ok);

    let post_ok = run_hook(
        HookMode::Post,
        Some(&json!({ "output_files": [written[0]] }).to_string()),
    )
    .unwrap();
    assert!(post_ok.ok);

    let _ = fs::remove_dir_all(&dir);
}
