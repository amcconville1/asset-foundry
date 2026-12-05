//! Blind judging: deterministic seeded candidate blinding, strip/board composition,
//! judge CLI invocation, and unblinding across passes, matching `foundry/bench/judge.py`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use foundry_core::rng::SplitMix64;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::BenchError;
use super::runner::shell_command;
use crate::blender::run_process_with_timeout;
use crate::sheet;

pub const DEFAULT_JUDGE_TIMEOUT: Duration = Duration::from_secs(900);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JudgePass {
    pub labels: BTreeMap<String, String>,
    pub result: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JudgedResult {
    pub criteria: BTreeMap<String, f64>,
    pub passes: usize,
    pub quality: Option<f64>,
    pub notes: Vec<String>,
}

fn label_for_index(i: usize) -> String {
    if i < 26 {
        ((b'A' + i as u8) as char).to_string()
    } else {
        format!("C{i}")
    }
}

/// Deterministic `{letter: run_id}` permutation for a given `seed`.
pub fn blind(run_ids: &[String], seed: u64) -> BTreeMap<String, String> {
    let mut ids = run_ids.to_vec();
    ids.sort();
    let mut rng = SplitMix64::new(seed);
    for i in (1..ids.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        ids.swap(i, j);
    }
    let mut out = BTreeMap::new();
    for (i, rid) in ids.into_iter().enumerate() {
        out.insert(label_for_index(i), rid);
    }
    out
}

/// Single-row candidate strip under its blind letter.
pub fn strip(
    label: &str,
    views: &[PathBuf],
    out: &Path,
    cell_h: u32,
) -> Result<PathBuf, BenchError> {
    Ok(sheet::compose_bench_strip(label, views, out, cell_h)?)
}

/// Multi-row candidate strip under its blind letter.
pub fn strip_rows(
    label: &str,
    rows: &[Vec<PathBuf>],
    out: &Path,
    cell_h: u32,
) -> Result<PathBuf, BenchError> {
    Ok(sheet::compose_bench_strip_rows(label, rows, out, cell_h)?)
}

/// Vertical stack of reference and candidate strips.
pub fn board(images: &[PathBuf], out: &Path) -> Result<PathBuf, BenchError> {
    Ok(sheet::compose_bench_board(images, out)?)
}

/// Execute the judge command in `cwd` with `payload` on stdin and parse its JSON verdict.
pub fn ask(
    cmd_str: &str,
    payload: &Value,
    cwd: &Path,
    timeout: Duration,
) -> Result<Value, BenchError> {
    let input_bytes = serde_json::to_vec(payload).map_err(|source| BenchError::Json {
        path: cwd.join("payload.json"),
        source,
    })?;
    let mut cmd = shell_command(cmd_str);
    cmd.current_dir(cwd);
    let out = run_process_with_timeout(&mut cmd, Some(&input_bytes), timeout)
        .map_err(|e| BenchError::Runtime(format!("failed to run judge {cmd_str:?}: {e}")))?;

    if out.timed_out {
        return Err(BenchError::Runtime(format!(
            "judge timed out after {:.0} s",
            timeout.as_secs_f64()
        )));
    }
    if out.status != 0 {
        let err_txt = String::from_utf8_lossy(&out.stderr);
        let msg = err_txt.trim();
        let raw = if msg.is_empty() {
            String::from_utf8_lossy(&out.stdout).trim().to_string()
        } else {
            msg.to_string()
        };
        let tail: String = raw
            .chars()
            .rev()
            .take(300)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        return Err(BenchError::Runtime(format!(
            "judge failed (exit {}): {tail}",
            out.status
        )));
    }

    let res: Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| BenchError::Runtime(format!("judge did not print valid JSON: {e}")))?;

    let scores = res.get("scores").and_then(Value::as_object);
    let mut missing = Vec::new();
    if let Some(cands) = payload.get("candidates").and_then(Value::as_object) {
        for k in cands.keys() {
            if !scores.is_some_and(|s| s.contains_key(k)) {
                missing.push(k.clone());
            }
        }
    }
    if !missing.is_empty() {
        return Err(BenchError::Runtime(format!(
            "judge JSON needs 'scores' for every candidate; missing {missing:?}"
        )));
    }

    Ok(res)
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// Average blinded pass verdicts back onto unblinded run IDs.
pub fn unblind(passes: &[JudgePass], criteria: &[String]) -> BTreeMap<String, JudgedResult> {
    struct Slot {
        scores: BTreeMap<String, Vec<f64>>,
        notes: Vec<String>,
    }

    let mut per_run: BTreeMap<String, Slot> = BTreeMap::new();
    for p in passes {
        let scores_obj = p.result.get("scores").and_then(Value::as_object);
        let notes_obj = p.result.get("notes").and_then(Value::as_object);
        for (letter, rid) in &p.labels {
            let slot = per_run.entry(rid.clone()).or_insert_with(|| Slot {
                scores: criteria.iter().map(|c| (c.clone(), Vec::new())).collect(),
                notes: Vec::new(),
            });
            if let Some(got) = scores_obj
                .and_then(|s| s.get(letter))
                .and_then(Value::as_object)
            {
                for c in criteria {
                    if let Some(val) = got.get(c).and_then(Value::as_f64) {
                        slot.scores.entry(c.clone()).or_default().push(val);
                    }
                }
            }
            if let Some(note) = notes_obj
                .and_then(|n| n.get(letter))
                .and_then(Value::as_str)
                && !note.is_empty()
            {
                slot.notes.push(note.to_string());
            }
        }
    }

    let mut out = BTreeMap::new();
    for (rid, slot) in per_run {
        let mut means = BTreeMap::new();
        let mut max_passes = 0usize;
        for (c, vals) in &slot.scores {
            max_passes = max_passes.max(vals.len());
            if !vals.is_empty() {
                let avg = vals.iter().sum::<f64>() / (vals.len() as f64);
                means.insert(c.clone(), round2(avg));
            }
        }
        let quality = if means.is_empty() {
            None
        } else {
            let q = means.values().sum::<f64>() / (means.len() as f64);
            Some(round2(q))
        };
        out.insert(
            rid,
            JudgedResult {
                criteria: means,
                passes: max_passes,
                quality,
                notes: slot.notes,
            },
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::find_python;
    use image::{Rgba, RgbaImage};
    use serde_json::json;
    use std::fs;

    #[test]
    fn blind_labels_are_stable_per_seed_and_differ_between_passes() {
        let ids: Vec<String> = (0..6).map(|i| format!("run{i}")).collect();
        let rev: Vec<String> = ids.iter().rev().cloned().collect();
        assert_eq!(blind(&ids, 1), blind(&rev, 1));

        let b1 = blind(&ids, 1);
        let mut vals: Vec<String> = b1.values().cloned().collect();
        vals.sort();
        assert_eq!(vals, ids);
        assert_ne!(b1, blind(&ids, 2));
    }

    #[test]
    fn strip_board_and_judge_command_round_trip() {
        let Some(python) = find_python() else {
            return;
        };
        let tmp = std::env::temp_dir().join(format!("foundry_bench_judge_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let mut views = Vec::new();
        for i in 0..3 {
            let p = tmp.join(format!("v{i}.png"));
            RgbaImage::from_pixel(80, 100, Rgba([90, 90, 90, 255]))
                .save(&p)
                .unwrap();
            views.push(p);
        }
        let a = strip("A", &views, &tmp.join("j").join("A.png"), 100).unwrap();
        let a_dim = image::open(&a).unwrap().to_rgb8().dimensions();
        assert!(a_dim.0 > 240);
        let brd = board(
            &[views[0].clone(), a.clone()],
            &tmp.join("j").join("board.png"),
        )
        .unwrap();
        let b_dim = image::open(&brd).unwrap().to_rgb8().dimensions();
        assert!(b_dim.1 > 200);

        let script = tmp.join("mock_judge.py");
        fs::write(
            &script,
            "import json, sys\n\
             p = json.load(sys.stdin)\n\
             print(json.dumps({'scores': {k: {c: (8 if k == 'A' else 4) for c in p['criteria']} for k in p['candidates']}, 'notes': {'A': 'close'}}))\n",
        )
        .unwrap();
        let payload = json!({
            "criteria": ["silhouette", "overall"],
            "candidates": {"A": a.to_string_lossy(), "B": a.to_string_lossy()}
        });
        let cmd = format!("\"{}\" \"{}\"", python.display(), script.display());
        let res = ask(&cmd, &payload, &tmp, DEFAULT_JUDGE_TIMEOUT).unwrap();
        assert_eq!(res["scores"]["B"]["overall"], 4);

        let bad = tmp.join("bad_judge.py");
        fs::write(&bad, "print('{\"scores\": {\"A\": {}}}')\n").unwrap();
        let bad_cmd = format!("\"{}\" \"{}\"", python.display(), bad.display());
        let err = ask(&bad_cmd, &payload, &tmp, DEFAULT_JUDGE_TIMEOUT)
            .unwrap_err()
            .to_string();
        assert!(err.contains("missing") && err.contains('B'));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn unblind_averages_passes_back_onto_runs() {
        let passes = vec![
            JudgePass {
                labels: BTreeMap::from([("A".into(), "x".into()), ("B".into(), "y".into())]),
                result: json!({
                    "scores": {
                        "A": {"silhouette": 8, "overall": 6},
                        "B": {"silhouette": 2, "overall": 4}
                    },
                    "notes": {"A": "good"}
                }),
            },
            JudgePass {
                labels: BTreeMap::from([("A".into(), "y".into()), ("B".into(), "x".into())]),
                result: json!({
                    "scores": {
                        "A": {"silhouette": 4, "overall": 4},
                        "B": {"silhouette": 6, "overall": 8}
                    }
                }),
            },
        ];
        let got = unblind(&passes, &["silhouette".into(), "overall".into()]);
        assert_eq!(
            got["x"].criteria,
            BTreeMap::from([("overall".into(), 7.0), ("silhouette".into(), 7.0)])
        );
        assert_eq!(got["x"].quality, Some(7.0));
        assert_eq!(got["y"].quality, Some(3.5));
        assert_eq!(got["x"].notes, vec!["good"]);
        assert_eq!(got["x"].passes, 2);
    }
}
