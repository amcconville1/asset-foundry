//! Agent transcript cost, tool-call, image-look, forbidden-call, and friction parsers,
//! matching `foundry/bench/usage.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const IMAGE_SUFFIXES: &[&str] = &[".png", ".jpg", ".jpeg", ".webp"];

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input: u64,
    pub cache_write: u64,
    pub cache_read: u64,
    pub output: u64,
    pub total: u64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct UsageReport {
    pub finished: bool,
    pub cost_usd: Option<f64>,
    pub seconds: Option<f64>,
    pub api_seconds: Option<f64>,
    pub turns: Option<u64>,
    pub tokens: TokenUsage,
    pub tool_calls: BTreeMap<String, u64>,
    pub tool_errors: u64,
    pub looks: u64,
    pub forbidden: Vec<String>,
}

pub fn empty() -> UsageReport {
    UsageReport::default()
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn tokens_from_val(u: &Value) -> TokenUsage {
    let input = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
    let cache_write = u
        .get("cache_creation_input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_read = u
        .get("cache_read_input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output = u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
    TokenUsage {
        input,
        cache_write,
        cache_read,
        output,
        total: input + cache_write + cache_read + output,
    }
}

fn has_image_suffix(target: &str) -> bool {
    let low = target.to_lowercase();
    IMAGE_SUFFIXES.iter().any(|s| low.ends_with(s))
}

fn collect_value_text(val: &Value, out: &mut String) {
    match val {
        Value::Null => {}
        Value::Bool(b) => {
            out.push_str(if *b { "true" } else { "false" });
            out.push('\n');
        }
        Value::Number(n) => {
            out.push_str(&n.to_string());
            out.push('\n');
        }
        Value::String(s) => {
            out.push_str(s);
            out.push('\n');
        }
        Value::Array(arr) => {
            for item in arr {
                collect_value_text(item, out);
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                out.push_str(k);
                out.push('\n');
                collect_value_text(v, out);
            }
        }
    }
}

fn check_forbidden_value(val: &Value, forbid_low: &[String], hits: &mut BTreeSet<String>) {
    if forbid_low.is_empty() {
        return;
    }
    let mut unescaped = String::new();
    collect_value_text(val, &mut unescaped);
    let unescaped_low = unescaped.to_lowercase();
    let dumped_low = serde_json::to_string(val)
        .unwrap_or_default()
        .to_lowercase();
    for f in forbid_low {
        if unescaped_low.contains(f) || dumped_low.contains(f) {
            hits.insert(f.clone());
        }
    }
}

/// Parse a Claude-style `stream-json` NDJSON transcript.
pub fn parse_stream_json(path: &Path, forbid: &[String]) -> UsageReport {
    let mut rep = empty();
    let Ok(bytes) = fs::read(path) else {
        return rep;
    };
    let text = String::from_utf8_lossy(&bytes);
    let forbid_low: Vec<String> = forbid.iter().map(|s| s.to_lowercase()).collect();
    let mut per_message: BTreeMap<String, Value> = BTreeMap::new();
    let mut forbidden_hits: BTreeSet<String> = BTreeSet::new();

    for line in text.lines() {
        let Ok(d) = serde_json::from_str::<Value>(line) else {
            continue; // truncated last line after a kill
        };
        let kind = d.get("type").and_then(Value::as_str);
        let msg = d.get("message").and_then(Value::as_object);
        let content = msg.and_then(|m| m.get("content")).and_then(Value::as_array);

        if kind == Some("assistant") {
            if let Some(m) = msg
                && let Some(id) = m.get("id").and_then(Value::as_str)
                && !id.is_empty()
                && let Some(usage_val) = m.get("usage")
                && usage_val.as_object().is_some_and(|o| !o.is_empty())
            {
                per_message.insert(id.to_string(), usage_val.clone());
            }
            if let Some(items) = content {
                for c in items {
                    if c.get("type").and_then(Value::as_str) != Some("tool_use") {
                        continue;
                    }
                    let name = c.get("name").and_then(Value::as_str).unwrap_or("?");
                    *rep.tool_calls.entry(name.to_string()).or_insert(0) += 1;

                    let inp = c
                        .get("input")
                        .filter(|v| v.is_object())
                        .cloned()
                        .unwrap_or_else(|| serde_json::json!({}));
                    let target = inp.get("file_path").and_then(Value::as_str).unwrap_or("");
                    if name == "Read" && has_image_suffix(target) {
                        rep.looks += 1;
                    }
                    if name != "Write" && name != "Edit" {
                        check_forbidden_value(&inp, &forbid_low, &mut forbidden_hits);
                    }
                }
            }
        } else if kind == Some("user") {
            if let Some(items) = content {
                for c in items {
                    if c.get("type").and_then(Value::as_str) == Some("tool_result")
                        && c.get("is_error").and_then(Value::as_bool) == Some(true)
                    {
                        rep.tool_errors += 1;
                    }
                }
            }
        } else if kind == Some("result") {
            rep.finished = !d.get("is_error").and_then(Value::as_bool).unwrap_or(false);
            rep.cost_usd = d.get("total_cost_usd").and_then(Value::as_f64);
            rep.seconds = d
                .get("duration_ms")
                .and_then(Value::as_f64)
                .map(|ms| round1(ms / 1000.0));
            rep.api_seconds = d
                .get("duration_api_ms")
                .and_then(Value::as_f64)
                .map(|ms| round1(ms / 1000.0));
            rep.turns = d.get("num_turns").and_then(Value::as_u64);
            if let Some(u) = d.get("usage")
                && u.as_object().is_some_and(|o| !o.is_empty())
            {
                rep.tokens = tokens_from_val(u);
            }
        }
    }

    if rep.tokens.total == 0 && !per_message.is_empty() {
        let mut summed = TokenUsage::default();
        for u in per_message.values() {
            let t = tokens_from_val(u);
            summed.input += t.input;
            summed.cache_write += t.cache_write;
            summed.cache_read += t.cache_read;
            summed.output += t.output;
        }
        summed.total = summed.input + summed.cache_write + summed.cache_read + summed.output;
        rep.tokens = summed;
    }

    rep.forbidden = forbidden_hits.into_iter().collect();
    rep
}

/// Parse a `json-stats` single-JSON-object transcript.
pub fn parse_json_stats(path: &Path) -> UsageReport {
    let mut rep = empty();
    let Ok(bytes) = fs::read(path) else {
        return rep;
    };
    let text = String::from_utf8_lossy(&bytes);
    let Some(start) = text.find('{') else {
        return rep;
    };
    let Ok(data) = serde_json::from_str::<Value>(&text[start..]) else {
        return rep;
    };
    let Some(stats) = data.get("stats").and_then(Value::as_object) else {
        return rep;
    };

    let mut tok = TokenUsage::default();
    let mut api_ms: u64 = 0;
    if let Some(models) = stats.get("models").and_then(Value::as_object) {
        for model in models.values() {
            if let Some(t) = model.get("tokens").and_then(Value::as_object) {
                let cached = t.get("cached").and_then(Value::as_u64).unwrap_or(0);
                let prompt = t.get("prompt").and_then(Value::as_u64).unwrap_or(0);
                let candidates = t.get("candidates").and_then(Value::as_u64).unwrap_or(0);
                let thoughts = t.get("thoughts").and_then(Value::as_u64).unwrap_or(0);
                tok.cache_read += cached;
                tok.input += prompt.saturating_sub(cached);
                tok.output += candidates + thoughts;
            }
            api_ms += model
                .get("api")
                .and_then(|a| a.get("totalLatencyMs"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
        }
    }
    tok.total = tok.input + tok.cache_write + tok.cache_read + tok.output;

    rep.finished = data.get("error").is_none();
    rep.tokens = tok;
    rep.turns = None;
    rep.api_seconds = if api_ms > 0 {
        Some(round1(api_ms as f64 / 1000.0))
    } else {
        None
    };

    if let Some(tools) = stats.get("tools").and_then(Value::as_object) {
        rep.tool_errors = tools.get("totalFail").and_then(Value::as_u64).unwrap_or(0);
        if let Some(by_name) = tools.get("byName").and_then(Value::as_object) {
            for (k, v) in by_name {
                let count = v.get("count").and_then(Value::as_u64).unwrap_or(0);
                rep.tool_calls.insert(k.clone(), count);
            }
        }
    }

    rep
}

/// Parse an `agy-stream-json` NDJSON transcript (`step_update` and `result` events).
pub fn parse_agy_stream_json(path: &Path, forbid: &[String]) -> UsageReport {
    let mut rep = empty();
    let Ok(bytes) = fs::read(path) else {
        return rep;
    };
    let text = String::from_utf8_lossy(&bytes);
    let forbid_low: Vec<String> = forbid.iter().map(|s| s.to_lowercase()).collect();
    let mut forbidden_hits: BTreeSet<String> = BTreeSet::new();
    let mut tok = TokenUsage::default();
    let mut turns: u64 = 0;

    for line in text.lines() {
        let Ok(d) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let ev = d.get("event").and_then(Value::as_str);
        if ev == Some("step_update") {
            let Some(su) = d.get("step_update").and_then(Value::as_object) else {
                continue;
            };
            if su.get("state").and_then(Value::as_str) != Some("DONE") {
                continue;
            }
            let st = su.get("step_type").and_then(Value::as_str);
            if st == Some("agent_response") {
                turns += 1;
                if let Some(u) = su.get("usage").and_then(Value::as_object) {
                    tok.input += u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
                    tok.cache_read += u
                        .get("cache_read_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    tok.output += u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
                }
            } else if st == Some("tool") {
                let tname = su.get("tool_name").and_then(Value::as_str).unwrap_or("?");
                *rep.tool_calls.entry(tname.to_string()).or_insert(0) += 1;

                let ti = su.get("tool_info").and_then(Value::as_object);
                let params = ti
                    .and_then(|o| o.get("parameters"))
                    .filter(|v| v.is_object())
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));

                if matches!(tname, "read_file" | "view_file") {
                    let target = params
                        .get("Path")
                        .or_else(|| params.get("path"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if has_image_suffix(target) {
                        rep.looks += 1;
                    }
                }
                if !matches!(
                    tname,
                    "write_file" | "edit_file" | "write_to_file" | "replace_file_content"
                ) {
                    check_forbidden_value(&params, &forbid_low, &mut forbidden_hits);
                }
                let out_str = ti
                    .and_then(|o| o.get("output"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if out_str.contains("exited with code 1") || out_str.contains("Encountered error") {
                    rep.tool_errors += 1;
                }
            }
        } else if ev == Some("result")
            && let Some(res) = d.get("result").and_then(Value::as_object)
        {
            rep.finished = res.get("status").and_then(Value::as_str) == Some("SUCCESS");
            if let Some(secs) = res.get("duration_seconds").and_then(Value::as_f64) {
                rep.seconds = Some(round1(secs));
            }
        }
    }

    tok.total = tok.input + tok.cache_write + tok.cache_read + tok.output;
    rep.tokens = tok;
    rep.turns = if turns > 0 { Some(turns) } else { None };
    rep.forbidden = forbidden_hits.into_iter().collect();
    rep
}

/// Auto-detect an Antigravity transcript: its first line is a JSON object with `event` and no `type`.
pub fn is_agy(path: &Path) -> bool {
    let Ok(file) = fs::File::open(path) else {
        return false;
    };
    let mut reader = BufReader::new(file);
    let mut first = Vec::new();
    if reader.read_until(b'\n', &mut first).is_err() {
        return false;
    }
    let first_str = String::from_utf8_lossy(&first);
    let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&first_str) else {
        return false;
    };
    obj.contains_key("event") && !obj.contains_key("type")
}

/// Dispatch transcript parsing based on `kind` (`stream-json`, `json-stats`, `agy-stream-json`, `none`).
pub fn parse(kind: &str, path: &Path, forbid: &[String]) -> UsageReport {
    if !path.is_file() {
        return empty();
    }
    if kind == "agy-stream-json" || (matches!(kind, "stream-json" | "json-stats") && is_agy(path)) {
        return parse_agy_stream_json(path, forbid);
    }
    match kind {
        "stream-json" => parse_stream_json(path, forbid),
        "json-stats" => parse_json_stats(path),
        _ => empty(),
    }
}

/// Extract the text under the notes file's `## Friction` heading.
pub fn friction(notes_path: &Path) -> String {
    let Ok(bytes) = fs::read(notes_path) else {
        return String::new();
    };
    let text = String::from_utf8_lossy(&bytes);
    let mut keep: Vec<&str> = Vec::new();
    let mut level: Option<usize> = None;

    for line in text.lines() {
        if line.starts_with('#') {
            let depth = line.bytes().take_while(|&b| b == b'#').count();
            if level.is_none() && line.to_lowercase().contains("friction") {
                level = Some(depth);
                continue;
            }
            if let Some(lvl) = level
                && depth <= lvl
            {
                break;
            }
        }
        if level.is_some() {
            keep.push(line);
        }
    }
    keep.join("\n").trim().to_string()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    pub(crate) fn write_stream_transcript(
        path: &Path,
        cost: f64,
        out_tokens: u64,
        forbidden_call: bool,
    ) {
        let lines = vec![
            json!({"type": "system", "subtype": "init"}),
            json!({
                "type": "assistant",
                "message": {
                    "id": "m1",
                    "usage": {"input_tokens": 5, "output_tokens": 7},
                    "content": [
                        {"type": "tool_use", "name": "Read", "input": {"file_path": "reference.png"}},
                        {"type": "tool_use", "name": "Bash", "input": {"command": if forbidden_call { "foundry doctor" } else { "blender -b" }}}
                    ]
                }
            }),
            json!({
                "type": "user",
                "message": {
                    "content": [
                        {"type": "tool_result", "is_error": true, "content": "boom"},
                        {"type": "tool_result", "content": "fine"}
                    ]
                }
            }),
            json!({
                "type": "result",
                "is_error": false,
                "total_cost_usd": cost,
                "duration_ms": 120_000,
                "duration_api_ms": 90_000,
                "num_turns": 9,
                "usage": {
                    "input_tokens": 10,
                    "cache_creation_input_tokens": 100,
                    "cache_read_input_tokens": 1000,
                    "output_tokens": out_tokens
                }
            }),
        ];
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).unwrap();
        }
        let mut body = lines
            .into_iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        body.push_str("\n{\"truncated");
        fs::write(path, body).unwrap();
    }

    #[test]
    fn stream_json_usage_counts_cost_tools_errors_looks_and_forbidden() {
        let tmp = std::env::temp_dir().join(format!("foundry_bench_usage_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let log = tmp.join("t.jsonl");
        write_stream_transcript(&log, 1.25, 400, true);

        let u = parse("stream-json", &log, &["foundry".into()]);
        assert!(u.finished);
        assert_eq!(u.cost_usd, Some(1.25));
        assert_eq!(u.seconds, Some(120.0));
        assert_eq!(u.api_seconds, Some(90.0));
        assert_eq!(u.turns, Some(9));
        assert_eq!(
            u.tokens,
            TokenUsage {
                input: 10,
                cache_write: 100,
                cache_read: 1000,
                output: 400,
                total: 1510,
            }
        );
        assert_eq!(
            u.tool_calls,
            BTreeMap::from([("Bash".into(), 1), ("Read".into(), 1)])
        );
        assert_eq!(u.tool_errors, 1);
        assert_eq!(u.looks, 1);
        assert_eq!(u.forbidden, vec!["foundry"]);
        assert!(parse("stream-json", &log, &[]).forbidden.is_empty());
        assert_eq!(parse("none", &log, &[]).cost_usd, None);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn without_result_line_sums_deduplicated_messages() {
        let tmp =
            std::env::temp_dir().join(format!("foundry_bench_usage_nores_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let log = tmp.join("killed.jsonl");
        let txt = format!(
            "{}\n{}\n",
            json!({"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 3, "output_tokens": 4}, "content": []}}),
            json!({"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 3, "output_tokens": 9}, "content": []}})
        );
        fs::write(&log, txt).unwrap();

        let u = parse("stream-json", &log, &[]);
        assert!(!u.finished);
        assert_eq!(u.tokens.output, 9);
        assert_eq!(u.tokens.total, 12);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn stream_json_with_event_field_on_system_line_is_not_taken_for_agy() {
        let tmp =
            std::env::temp_dir().join(format!("foundry_bench_usage_sys_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let log = tmp.join("t.jsonl");
        write_stream_transcript(&log, 2.5, 400, false);
        let existing = fs::read_to_string(&log).unwrap();
        let head = format!(
            "{}\n{}\n",
            json!({"type": "system", "subtype": "session_state_changed", "state": "running"}),
            json!({"type": "system", "subtype": "ui_invalidate", "event": "ui.render"})
        );
        fs::write(&log, format!("{head}{existing}")).unwrap();

        let u = parse("stream-json", &log, &[]);
        assert!(u.finished);
        assert_eq!(u.cost_usd, Some(2.5));
        assert_eq!(u.turns, Some(9));
        assert_eq!(u.tokens.output, 400);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn agy_stream_json_auto_detect_and_explicit_parse() {
        let tmp =
            std::env::temp_dir().join(format!("foundry_bench_usage_agy_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let log = tmp.join("agy.jsonl");
        let lines = [
            json!({"event": "step_update", "step_update": {"state": "DONE", "step_type": "agent_response", "usage": {"input_tokens": 100, "cache_read_tokens": 40, "output_tokens": 25}}}),
            json!({"event": "step_update", "step_update": {"state": "RUNNING", "step_type": "agent_response", "usage": {"input_tokens": 999}}}),
            json!({"event": "step_update", "step_update": {"state": "DONE", "step_type": "tool", "tool_name": "view_file", "tool_info": {"parameters": {"Path": "ref.png"}, "output": "ok"}}}),
            json!({"event": "step_update", "step_update": {"state": "DONE", "step_type": "tool", "tool_name": "write_file", "tool_info": {"parameters": {"Path": "NOTES.md", "Content": "no foundry"}, "output": "ok"}}}),
            json!({"event": "step_update", "step_update": {"state": "DONE", "step_type": "tool", "tool_name": "run_command", "tool_info": {"parameters": {"CommandLine": "foundry doctor"}, "output": "exited with code 1"}}}),
            json!({"event": "result", "result": {"status": "SUCCESS", "duration_seconds": 12.34}}),
        ];
        fs::write(
            &log,
            lines
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )
        .unwrap();

        assert!(is_agy(&log));
        let u = parse("stream-json", &log, &["foundry".into()]);
        assert!(u.finished);
        assert_eq!(u.seconds, Some(12.3));
        assert_eq!(u.turns, Some(1));
        assert_eq!(u.looks, 1);
        assert_eq!(u.tool_errors, 1);
        assert_eq!(u.forbidden, vec!["foundry"]);
        assert_eq!(
            u.tokens,
            TokenUsage {
                input: 100,
                cache_write: 0,
                cache_read: 40,
                output: 25,
                total: 165,
            }
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn json_stats_reads_tokens_and_tool_counts() {
        let tmp =
            std::env::temp_dir().join(format!("foundry_bench_usage_js_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let log = tmp.join("g.jsonl");
        let payload = json!({
            "response": "done",
            "stats": {
                "models": {
                    "m-1": {"api": {"totalLatencyMs": 60_000}, "tokens": {"prompt": 1000, "candidates": 200, "cached": 700, "thoughts": 50}},
                    "m-2": {"api": {"totalLatencyMs": 30_000}, "tokens": {"prompt": 100, "candidates": 10, "cached": 0, "thoughts": 0}}
                },
                "tools": {"totalCalls": 5, "totalFail": 2, "byName": {"shell": {"count": 4}, "read_file": {"count": 1}}}
            }
        });
        fs::write(&log, format!("some banner line\n{payload}")).unwrap();

        let u = parse("json-stats", &log, &[]);
        assert!(u.finished);
        assert_eq!(u.cost_usd, None);
        assert_eq!(u.api_seconds, Some(90.0));
        assert_eq!(
            u.tokens,
            TokenUsage {
                input: 400,
                cache_write: 0,
                cache_read: 700,
                output: 260,
                total: 1360,
            }
        );
        assert_eq!(u.tool_errors, 2);
        assert_eq!(
            u.tool_calls,
            BTreeMap::from([("read_file".into(), 1), ("shell".into(), 4)])
        );

        let bad = tmp.join("bad.jsonl");
        fs::write(&bad, "not json at all").unwrap();
        assert_eq!(parse("json-stats", &bad, &[]).tokens.total, 0);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn friction_section_is_pulled_from_notes_and_write_notes_not_forbidden() {
        let tmp =
            std::env::temp_dir().join(format!("foundry_bench_usage_fr_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let notes = tmp.join("NOTES.md");
        fs::write(
            &notes,
            "# Notes\n## Approach\nA.\n## Friction\n- cmd X failed\n### detail\nmore\n## Wishlist\nW.\n",
        )
        .unwrap();
        assert_eq!(friction(&notes), "- cmd X failed\n### detail\nmore");
        assert_eq!(friction(&tmp.join("none.md")), "");

        let log = tmp.join("t.jsonl");
        fs::write(
            &log,
            json!({
                "type": "assistant",
                "message": {
                    "id": "m",
                    "content": [
                        {"type": "tool_use", "name": "Write", "input": {"file_path": "NOTES.md", "content": "I did not use the foundry tool."}},
                        {"type": "tool_use", "name": "Bash", "input": {"command": "blender -b"}}
                    ]
                }
            })
            .to_string(),
        )
        .unwrap();
        assert!(
            parse("stream-json", &log, &["foundry ".into()])
                .forbidden
                .is_empty()
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
