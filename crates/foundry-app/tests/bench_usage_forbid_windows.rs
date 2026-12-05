use std::fs;
use std::path::PathBuf;

use foundry_app::bench::usage;
use serde_json::json;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("foundry_usage_reg_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn stream_json_and_agy_detect_windows_backslash_forbid_paths() {
    let dir = temp_dir("win_forbid");
    let win_foundry = r"C:\proj\asset-foundry";

    let stream_log = dir.join("stream.jsonl");
    fs::write(
        &stream_log,
        json!({
            "type": "assistant",
            "message": {
                "id": "m1",
                "content": [
                    {"type": "tool_use", "name": "Bash", "input": {"command": format!(r"ls {win_foundry}\examples")}}
                ]
            }
        })
        .to_string(),
    )
    .unwrap();

    let s_rep = usage::parse("stream-json", &stream_log, &[win_foundry.to_string()]);
    assert_eq!(
        s_rep.forbidden,
        vec![win_foundry.to_lowercase()],
        "stream-json must match Windows backslash {{foundry}} paths inside tool_use input"
    );

    let agy_log = dir.join("agy.jsonl");
    fs::write(
        &agy_log,
        json!({
            "event": "step_update",
            "step_update": {
                "state": "DONE",
                "step_type": "tool",
                "tool_name": "run_command",
                "tool_info": {
                    "parameters": {"CommandLine": format!(r"dir {win_foundry}\assets")},
                    "output": "ok"
                }
            }
        })
        .to_string(),
    )
    .unwrap();

    let a_rep = usage::parse("agy-stream-json", &agy_log, &[win_foundry.to_string()]);
    assert_eq!(
        a_rep.forbidden,
        vec![win_foundry.to_lowercase()],
        "agy-stream-json must match Windows backslash {{foundry}} paths inside tool_info parameters"
    );

    let _ = fs::remove_dir_all(&dir);
}
