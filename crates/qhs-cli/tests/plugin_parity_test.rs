//! Automated Phase 9 plugin parity test (`plugin.json`, `mcp_config.json`, `hooks.json`,
//! 8 `plugin/commands/*.md`, 4 `plugin/skills/*/SKILL.md`, `AGENTS.md`, and `mcp.rs`).

use std::{collections::HashSet, fs, path::PathBuf};

use qhs_cli::mcp::{McpServer, tool_schemas};
use serde_json::{Value, json};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn plugin_manifests_skills_commands_hooks_and_mcp_are_1_to_1() {
    let root = repo_root();
    let plugin_dir = root.join("plugin");

    // 1. Legacy `plugin/skills/qhs/SKILL.md` must NOT exist.
    assert!(
        !plugin_dir.join("skills/qhs/SKILL.md").exists(),
        "legacy plugin/skills/qhs/SKILL.md must be deleted"
    );

    // 2. Parse `plugin.json` and `mcp_config.json`.
    let plugin_json: Value = serde_json::from_str(
        &fs::read_to_string(plugin_dir.join(".claude-plugin/plugin.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(plugin_json["version"], json!(env!("CARGO_PKG_VERSION")));
    assert_eq!(plugin_json["mcpServers"], json!("./mcp_config.json"));
    assert_eq!(plugin_json["skills"], json!("./skills"));
    assert_eq!(plugin_json["commands"], json!("./commands"));
    assert_eq!(plugin_json["hooks"], json!("./hooks/hooks.json"));

    let mcp_cfg: Value =
        serde_json::from_str(&fs::read_to_string(plugin_dir.join("mcp_config.json")).unwrap())
            .unwrap();
    assert_eq!(mcp_cfg["mcpServers"]["qhs"]["command"], json!("qhs"));
    assert_eq!(mcp_cfg["mcpServers"]["qhs"]["args"], json!(["mcp"]));

    // 3. Collect all 10 MCP tool names from `mcp.rs`.
    let mcp_tools: HashSet<String> = tool_schemas()
        .into_iter()
        .filter_map(|t| t["name"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(mcp_tools.len(), 10);

    // 4. Verify `hooks.json` registers all 4 hooks and references only valid `mcp__qhs__*` tools.
    let hooks_json: Value =
        serde_json::from_str(&fs::read_to_string(plugin_dir.join("hooks/hooks.json")).unwrap())
            .unwrap();
    let mut hook_cmds = Vec::new();
    for event in ["PreToolUse", "PostToolUse"] {
        let arr = hooks_json["hooks"][event].as_array().unwrap();
        assert_eq!(arr.len(), 2, "expected 2 {event} matchers");
        for entry in arr {
            let matcher = entry["matcher"].as_str().unwrap();
            assert!(matcher.starts_with("mcp__qhs__"), "bad matcher: {matcher}");
            let rest = matcher.strip_prefix("mcp__qhs__").unwrap();
            let inner = rest
                .strip_prefix('(')
                .and_then(|s| s.strip_suffix(')'))
                .unwrap_or(rest);
            for tool in inner.split('|') {
                assert!(
                    mcp_tools.contains(tool),
                    "hooks.json references unknown MCP tool `{tool}`"
                );
            }
            for h in entry["hooks"].as_array().unwrap() {
                hook_cmds.push(h["command"].as_str().unwrap().to_owned());
            }
        }
    }
    for expected in [
        "qhs hook pre-write",
        "qhs hook pre-decode",
        "qhs hook post-quality",
        "qhs hook post-passthrough",
    ] {
        assert!(
            hook_cmds.iter().any(|c| c == expected),
            "missing hook command `{expected}`"
        );
    }

    // 5. Verify 4 skills exist, have valid frontmatter, 40..=100 lines, and zero forbidden flags.
    let expected_skills = ["qhs-probe", "qhs-subtitles", "qhs-dubbing", "qhs-remux-hdr"];
    for skill in expected_skills {
        let p = plugin_dir.join("skills").join(skill).join("SKILL.md");
        assert!(p.is_file(), "missing skill {}", p.display());
        let text = fs::read_to_string(&p).unwrap();
        let lines = text.lines().count();
        assert!(
            (40..=100).contains(&lines),
            "skill `{skill}` has {lines} lines (expected 40..=100)"
        );
        assert!(text.starts_with("---\nname: "));
        assert!(text.contains("## Use when"));
        assert!(text.contains("## Do NOT trigger when"));
        assert!(text.contains("## Prohibited Actions"));
        assert!(!text.contains("--ffmpeg-fallback"));
    }

    // 6. Verify 8 commands match `mcp.rs` `prompts/list` 1-to-1.
    let mut cmd_names = HashSet::new();
    for entry in fs::read_dir(plugin_dir.join("commands")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "md") {
            let stem = path.file_stem().unwrap().to_str().unwrap().to_owned();
            let text = fs::read_to_string(&path).unwrap();
            assert!(text.starts_with("---\ndescription:"));
            assert!(text.contains("argument-hint:"));
            assert!(!text.contains("--ffmpeg-fallback"));
            cmd_names.insert(stem);
        }
    }
    assert_eq!(cmd_names.len(), 8);

    let srv = McpServer::new(None, None);
    let prompts_resp = srv
        .handle_json_line(r#"{"jsonrpc":"2.0","id":1,"method":"prompts/list","params":{}}"#)
        .unwrap();
    let prompt_names: HashSet<String> = prompts_resp["result"]["prompts"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|p| p["name"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(cmd_names, prompt_names);

    // 7. Zero `--ffmpeg-fallback` in AGENTS.md or mcp.rs.
    let agents_md = fs::read_to_string(root.join("AGENTS.md")).unwrap();
    assert!(!agents_md.contains("--ffmpeg-fallback"));
    let mcp_rs = fs::read_to_string(root.join("crates/qhs-cli/src/mcp.rs")).unwrap();
    assert!(!mcp_rs.contains("--ffmpeg-fallback"));
}
