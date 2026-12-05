//! Pure biomechanical motion expansion (`cycle`, `swing`), time-warp evaluation,
//! and strict animation spec validation matching `foundry/anim/spec.py` and `baker.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::rig::humanoid::{bone_mask, bone_masks_map};

use super::spec::{
    AnimError, COMPOSE_LAYER_KEYS, ClipKind, EVENT_KEYS, EventSpec, KEYFRAME_KEYS, LayerMode,
    POSE_PRESET_KEYS, PropSpec, RootMotion, TOP_LEVEL_KEYS, VALID_EASES, VALID_KINDS,
    VALID_LAYER_MODES, VALID_ROOT_MOTION, ValidatedAnimSpec, clip_keys_for_kind, default_bone_map,
    retarget_preset,
};

#[inline]
fn round_n(c: f64, decimals: usize) -> f64 {
    if !c.is_finite() {
        return c;
    }
    let s = format!("{c:.decimals$}");
    let v: f64 = s.parse().unwrap_or(0.0);
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn round1(c: f64) -> f64 {
    round_n(c, 1)
}

#[inline]
fn round2(c: f64) -> f64 {
    round_n(c, 2)
}

#[inline]
fn round3(c: f64) -> f64 {
    round_n(c, 3)
}

#[inline]
fn round4(c: f64) -> f64 {
    round_n(c, 4)
}

#[inline]
fn smootherstep(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

#[inline]
fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn norm3(v: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if n < 1e-6 {
        [0.0, 1.0, 0.0]
    } else {
        [v[0] / n, v[1] / n, v[2] / n]
    }
}

/// Rotate character-space vector `[right, forward, up]` by roll (about forward +Y),
/// pitch (about right +X), yaw (about up +Z).
fn rot_vec(v: [f64; 3], roll_deg: f64, pitch_deg: f64, yaw_deg: f64) -> [f64; 3] {
    let [mut x, mut y, mut z] = v;
    if roll_deg.abs() > 1e-5 {
        let (sr, cr) = roll_deg.to_radians().sin_cos();
        (x, z) = (x * cr - z * sr, x * sr + z * cr);
    }
    if pitch_deg.abs() > 1e-5 {
        let (sp, cp) = pitch_deg.to_radians().sin_cos();
        (y, z) = (y * cp - z * sp, y * sp + z * cp);
    }
    if yaw_deg.abs() > 1e-5 {
        let (sy, cy) = yaw_deg.to_radians().sin_cos();
        (x, y) = (x * cy + y * sy, -x * sy + y * cy);
    }
    [x, y, z]
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !out.has_root() {
                    out.push(comp.as_os_str());
                }
            }
            _ => out.push(comp.as_os_str()),
        }
    }
    out
}

fn resolve_relative_path(raw: &str, base_dir: Option<&Path>) -> String {
    let p = Path::new(raw);
    if p.is_absolute() {
        return normalize_path(p).to_string_lossy().into_owned();
    }
    match base_dir {
        Some(base) => normalize_path(&base.join(p)).to_string_lossy().into_owned(),
        None => raw.to_string(),
    }
}

/// Evaluate a piecewise-linear monotonic time-warp curve `[[u, v], ...]` in `[0..1]`.
pub fn eval_time_warp(u: f64, curve: Option<&[[f64; 2]]>) -> f64 {
    let u = u.clamp(0.0, 1.0);
    let Some(curve) = curve else {
        return u;
    };
    if curve.len() < 2 {
        return u;
    }
    let mut pts: Vec<[f64; 2]> = curve.to_vec();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
    if u <= pts[0][0] {
        return pts[0][1].clamp(0.0, 1.0);
    }
    for i in 1..pts.len() {
        let [x0, y0] = pts[i - 1];
        let [x1, y1] = pts[i];
        if u <= x1 {
            let span = (x1 - x0).max(1e-6);
            let t = (u - x0) / span;
            return (y0 + (y1 - y0) * t).clamp(0.0, 1.0);
        }
    }
    pts.last().map_or(u, |p| p[1].clamp(0.0, 1.0))
}

fn check_keys(obj: &Map<String, Value>, allowed: &[&str], ctx: &str) -> Result<(), AnimError> {
    let mut bad: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !allowed.contains(k))
        .collect();
    if !bad.is_empty() {
        bad.sort_unstable();
        let mut sorted_allowed: Vec<&str> = allowed.to_vec();
        sorted_allowed.sort_unstable();
        return Err(AnimError::msg(format!(
            "{ctx}: unknown key(s) {bad:?}; allowed: {sorted_allowed:?}"
        )));
    }
    Ok(())
}

fn parse_int_val(v: &Value, ctx: &str) -> Result<i64, AnimError> {
    if let Some(i) = v.as_i64() {
        return Ok(i);
    }
    if let Some(f) = v.as_f64()
        && f.is_finite()
        && f.fract() == 0.0
        && f >= (i64::MIN as f64)
        && f <= (i64::MAX as f64)
    {
        return Ok(f as i64);
    }
    Err(AnimError::msg(format!("{ctx}: expected integer (got {v})")))
}

fn parse_f64_val(v: &Value, ctx: &str) -> Result<f64, AnimError> {
    let f = v
        .as_f64()
        .ok_or_else(|| AnimError::msg(format!("{ctx}: expected number (got {v})")))?;
    if !f.is_finite() {
        return Err(AnimError::msg(format!("{ctx}: must be finite (got {v})")));
    }
    Ok(f)
}

fn get_f64_or(obj: &Map<String, Value>, key: &str, default: f64) -> Result<f64, AnimError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => parse_f64_val(v, key),
    }
}

fn get_opt_f64(obj: &Map<String, Value>, key: &str) -> Result<Option<f64>, AnimError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => parse_f64_val(v, key).map(Some),
    }
}

fn parse_vec3_val(v: &Value, ctx: &str) -> Result<[f64; 3], AnimError> {
    let arr = v
        .as_array()
        .ok_or_else(|| AnimError::msg(format!("{ctx}: expected 3-number array (got {v})")))?;
    if arr.len() != 3 {
        return Err(AnimError::msg(format!(
            "{ctx}: expected 3 numbers (got {})",
            arr.len()
        )));
    }
    let mut out = [0.0; 3];
    for (i, item) in arr.iter().enumerate() {
        out[i] = parse_f64_val(item, &format!("{ctx}[{i}]"))?;
    }
    Ok(out)
}

fn get_vec3_or(
    obj: &Map<String, Value>,
    key: &str,
    default: [f64; 3],
) -> Result<[f64; 3], AnimError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => parse_vec3_val(v, key),
    }
}

fn get_opt_vec3(obj: &Map<String, Value>, key: &str) -> Result<Option<[f64; 3]>, AnimError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => parse_vec3_val(v, key).map(Some),
    }
}

fn get_bool_or(obj: &Map<String, Value>, key: &str, default: bool) -> Result<bool, AnimError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(other) => Err(AnimError::msg(format!(
            "{key}: expected boolean (got {other})"
        ))),
    }
}

fn is_json_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn validate_poses(
    raw: Option<&Value>,
) -> Result<BTreeMap<String, BTreeMap<String, Value>>, AnimError> {
    let mut out = BTreeMap::new();
    let Some(val) = raw else {
        return Ok(out);
    };
    if val.is_null() {
        return Ok(out);
    }
    let obj = val.as_object().ok_or_else(|| {
        AnimError::msg("'poses' must be an object mapping pose names to keyframe dicts")
    })?;
    for (pname, pval) in obj {
        let pobj = pval
            .as_object()
            .ok_or_else(|| AnimError::msg(format!("pose {pname:?}: must be a JSON object")))?;
        check_keys(pobj, &POSE_PRESET_KEYS, &format!("pose {pname:?}"))?;
        if let Some(ease_val) = pobj.get("ease") {
            let ease = ease_val.as_str().unwrap_or("");
            if !VALID_EASES.contains(&ease) {
                let mut sorted_eases = VALID_EASES;
                sorted_eases.sort_unstable();
                return Err(AnimError::msg(format!(
                    "pose {pname:?}: invalid ease {ease_val}; expected {sorted_eases:?}"
                )));
            }
        }
        let cloned: BTreeMap<String, Value> =
            pobj.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        out.insert(pname.clone(), cloned);
    }
    Ok(out)
}

fn validate_events(
    raw: Option<&Value>,
    frames: usize,
    fps: usize,
    clip_name: &str,
) -> Result<Vec<EventSpec>, AnimError> {
    let Some(val) = raw else {
        return Ok(Vec::new());
    };
    if val.is_null() {
        return Ok(Vec::new());
    }
    let arr = val
        .as_array()
        .ok_or_else(|| AnimError::msg(format!("clip {clip_name:?}: 'events' must be a list")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, ev) in arr.iter().enumerate() {
        let ev_obj = ev.as_object().ok_or_else(|| {
            AnimError::msg(format!(
                "clip {clip_name:?} event[{idx}]: must be a JSON object"
            ))
        })?;
        check_keys(
            ev_obj,
            &EVENT_KEYS,
            &format!("clip {clip_name:?} event[{idx}]"),
        )?;
        let ename = ev_obj
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("")
            .to_string();
        if ename.is_empty() {
            return Err(AnimError::msg(format!(
                "clip {clip_name:?} event[{idx}]: missing non-empty 'name'"
            )));
        }
        let f_val = ev_obj.get("frame").ok_or_else(|| {
            AnimError::msg(format!("clip {clip_name:?} event[{idx}]: missing 'frame'"))
        })?;
        let f_i64 = parse_int_val(f_val, &format!("clip {clip_name:?} event[{idx}].frame"))?;
        if f_i64 < 0 || (f_i64 as usize) > frames {
            return Err(AnimError::msg(format!(
                "clip {clip_name:?} event {ename:?}: frame {f_i64} outside [0, {frames}]"
            )));
        }
        let f = f_i64 as usize;
        let time_s = round4((f as f64) / (fps.max(1) as f64));
        let fraction = round4((f as f64) / (frames.max(1) as f64));
        let data = ev_obj.get("data").cloned();
        out.push(EventSpec {
            frame: f,
            name: ename,
            time_s,
            fraction,
            data,
        });
    }
    out.sort_by(|a, b| a.frame.cmp(&b.frame).then_with(|| a.name.cmp(&b.name)));
    Ok(out)
}

/// Asymmetric biomechanical foot curve for one leg (`phase` in `[0, 1)`).
/// Returns `(forward_m, up_m, toe_lift_deg)`.
fn gait_foot(phase: f64, stride: f64, lift: f64, stance_duty: f64) -> (f64, f64, f64) {
    let p = phase.rem_euclid(1.0);
    let half = stride * 0.5;
    if p < stance_duty {
        let u = p / stance_duty;
        let fwd = half - stride * u;
        let up = 0.0;
        let toe = if u > 0.65 {
            smootherstep((u - 0.65) / 0.35) * 34.0
        } else {
            0.0
        };
        return (fwd, up, toe);
    }
    let u = (p - stance_duty) / (1.0 - stance_duty);
    let fwd = -half + stride * smootherstep(u);
    let up = (PI * u.powf(0.85)).sin() * lift;
    let toe = if u < 0.35 {
        (1.0 - smootherstep(u / 0.35)) * 28.0
    } else {
        0.0
    };
    (fwd, up, toe)
}

/// Expand a `kind: "cycle"` locomotion spec into dense, seamlessly looping biomechanical keyframes.
pub fn expand_cycle(clip: &Map<String, Value>) -> Result<Vec<Map<String, Value>>, AnimError> {
    let f_val = clip
        .get("frames")
        .ok_or_else(|| AnimError::msg("cycle clip missing 'frames'"))?;
    let frames_i64 = parse_int_val(f_val, "frames")?;
    if frames_i64 <= 0 {
        return Err(AnimError::msg(format!(
            "'frames' must be positive (got {frames_i64})"
        )));
    }
    let frames = frames_i64 as usize;

    let stride = get_f64_or(clip, "stride_length", 0.72)?;
    let width = get_f64_or(clip, "stride_width", 0.03)?;
    let lift = get_f64_or(clip, "lift_height", 0.16)?;
    let stance_duty = get_f64_or(clip, "stance_duty", 0.44)?;
    let base_drop = get_f64_or(clip, "hip_drop", 0.07)?;
    let bob = get_f64_or(clip, "hip_bob", 0.042)?;
    let sway = get_f64_or(clip, "hip_sway", 0.028)?;
    let bend = get_f64_or(clip, "torso_lean", 14.0)?;
    let twist_amp = get_f64_or(clip, "torso_twist", 14.0)?;
    let lean_amp = get_f64_or(clip, "torso_roll", 4.5)?;
    let pelvis_twist_amp = get_f64_or(clip, "pelvis_twist", 8.0)?;
    let pelvis_roll_amp = get_f64_or(clip, "pelvis_roll", 4.0)?;
    let arm_swing = get_f64_or(clip, "arm_swing", 0.28)?;
    let carry_bob = get_f64_or(clip, "carry_bob_scale", 0.70)?;
    let two_hand = get_opt_f64(clip, "two_handed_grip")?;
    let carry_sway_r = get_f64_or(
        clip,
        "carry_sway_r",
        if two_hand.is_some() { 0.055 } else { 0.11 },
    )?;
    let carry_sway_l = get_f64_or(clip, "carry_sway_l", 0.065)?;
    let carry_aim_sway = get_f64_or(clip, "carry_aim_sway_deg", 10.0)?;
    let shoulder_bob = get_f64_or(clip, "shoulder_bob", 3.0)?;

    let carry_r = get_opt_vec3(clip, "carry_hand_r")?;
    let carry_aim_r = get_opt_vec3(clip, "carry_aim_r")?;
    let carry_l = get_opt_vec3(clip, "carry_hand_l")?;
    let carry_aim_l = get_opt_vec3(clip, "carry_aim_l")?;
    let elbow = clip.get("elbow").filter(|v| is_json_truthy(v));

    // Dense sampling (at least 12 intervals, up to 16, capped at frames)
    let steps = frames.min(12.max(frames.min(16)));
    let mut keys: Vec<Map<String, Value>> = Vec::with_capacity(steps + 2);

    for idx in 0..=steps {
        let phase = (idx as f64) / (steps as f64);
        let f = ((frames as f64) * phase).round_ties_even() as i64;
        if let Some(prev) = keys.last()
            && let Some(prev_f) = prev.get("f").and_then(Value::as_i64)
            && f <= prev_f
        {
            continue;
        }
        let ang = 2.0 * PI * phase;
        let (lf_fwd, lf_up, lf_toe) = gait_foot(phase, stride, lift, stance_duty);
        let (rf_fwd, rf_up, rf_toe) = gait_foot(phase + 0.5, stride, lift, stance_duty);

        let vert_bob = -(2.0 * ang + 0.35).sin() * bob;
        let drop = base_drop - vert_bob;
        let lat_shift = -ang.sin() * sway;
        let p_twist = ang.cos() * pelvis_twist_amp;
        let p_roll = -ang.sin() * pelvis_roll_amp;
        let twist = -ang.cos() * (twist_amp + pelvis_twist_amp * 0.75);
        let roll = ang.sin() * lean_amp;
        let head_yaw = ang.cos() * (twist_amp * 0.65);
        let head_pitch = -(bend * 0.55) - (2.0 * ang).sin() * 2.0;

        let lag_bob = -(2.0 * ang - 0.55).sin() * bob * carry_bob;
        let lag_fwd_r = (ang - 0.25).cos() * carry_sway_r;
        let lag_lat_r = -(ang - 0.25).sin() * (carry_sway_r * 0.55);
        let lag_fwd_l = -(ang - 0.25).cos() * carry_sway_l;
        let lag_lat_l = -(ang - 0.25).sin() * (carry_sway_l * 0.45);

        let mut key = Map::new();
        key.insert("f".into(), json!(f));
        key.insert("drop".into(), json!(round4(drop)));
        key.insert("shift".into(), json!([round4(lat_shift), 0.0]));
        key.insert("pelvis_twist".into(), json!(round2(p_twist)));
        key.insert("pelvis_roll".into(), json!(round2(p_roll)));
        key.insert("bend".into(), json!(round2(bend + (2.0 * ang).sin() * 2.8)));
        key.insert("twist".into(), json!(round2(twist)));
        key.insert("lean".into(), json!(round2(roll)));
        key.insert("head_yaw".into(), json!(round2(head_yaw)));
        key.insert("head_pitch".into(), json!(round2(head_pitch)));
        key.insert(
            "shoulder_drop".into(),
            json!(round2((2.0 * ang - 0.3).sin() * shoulder_bob)),
        );
        key.insert(
            "step".into(),
            json!({
                "L": [round4(-width), round4(lf_fwd), round4(lf_up)],
                "R": [round4(width), round4(rf_fwd), round4(rf_up)],
            }),
        );
        key.insert(
            "toes".into(),
            json!({
                "L": round1(lf_toe),
                "R": round1(rf_toe),
            }),
        );
        key.insert(
            "ease".into(),
            json!(if steps >= 12 { "linear" } else { "smooth" }),
        );

        if let Some(cr) = carry_r {
            key.insert(
                "hand_r".into(),
                json!([
                    round4(cr[0] + lag_lat_r),
                    round4(cr[1] + lag_fwd_r),
                    round4(cr[2] + lag_bob),
                ]),
            );
        } else {
            key.insert(
                "hand_r".into(),
                json!([
                    0.28,
                    round4(0.08 + (ang - 0.15).cos() * arm_swing),
                    round4(1.04 + (ang - 0.15).cos().max(0.0) * 0.12),
                ]),
            );
        }

        if let Some(car) = carry_aim_r {
            let aim_wobble = rot_vec(
                car,
                (ang - 0.35).sin() * (carry_aim_sway * 0.6),
                (ang - 0.35).cos() * carry_aim_sway,
                (ang - 0.25).cos() * (carry_aim_sway * 0.7),
            );
            let n = norm3(aim_wobble);
            key.insert(
                "aim_r".into(),
                json!([round4(n[0]), round4(n[1]), round4(n[2])]),
            );
        }

        if let Some(th) = two_hand {
            key.insert("two_handed_grip".into(), json!(th));
        } else if let Some(cl) = carry_l {
            key.insert(
                "hand_l".into(),
                json!([
                    round4(cl[0] + lag_lat_l),
                    round4(cl[1] + lag_fwd_l),
                    round4(cl[2] + lag_bob * 0.85),
                ]),
            );
            if let Some(cal) = carry_aim_l {
                let aim_lw = rot_vec(
                    cal,
                    (ang - 0.3).sin() * 4.0,
                    (2.0 * ang - 0.4).sin() * 3.5,
                    -(ang - 0.25).cos() * 8.0,
                );
                let n = norm3(aim_lw);
                key.insert(
                    "aim_l".into(),
                    json!([round4(n[0]), round4(n[1]), round4(n[2])]),
                );
            }
        } else {
            key.insert(
                "hand_l".into(),
                json!([
                    -0.28,
                    round4(0.08 - (ang - 0.15).cos() * arm_swing),
                    round4(1.04 + (-(ang - 0.15).cos()).max(0.0) * 0.12),
                ]),
            );
        }

        if let Some(el) = elbow {
            key.insert("elbow".into(), el.clone());
        }
        keys.push(key);
    }

    // Guarantee exact final frame matches frame 0 for seamless looping
    let last_f = keys
        .last()
        .and_then(|k| k.get("f"))
        .and_then(Value::as_i64)
        .unwrap_or(-1);
    if last_f != frames as i64 {
        let mut end_k = keys[0].clone();
        end_k.insert("f".into(), json!(frames));
        keys.push(end_k);
    } else {
        let first = keys[0].clone();
        let last = keys.last_mut().expect("keys non-empty");
        for k_name in [
            "drop",
            "shift",
            "pelvis_twist",
            "pelvis_roll",
            "bend",
            "twist",
            "lean",
            "head_yaw",
            "head_pitch",
            "shoulder_drop",
            "step",
            "toes",
            "hand_r",
            "hand_l",
            "aim_r",
            "aim_l",
        ] {
            if let Some(val) = first.get(k_name) {
                last.insert(k_name.into(), val.clone());
            }
        }
    }

    Ok(keys)
}

fn swing_progress(u: f64, windup: f64, contact: f64, follow: f64) -> (f64, f64) {
    let u = u.clamp(0.0, 1.0);
    if u <= windup {
        let t = u / windup.max(1e-4);
        return (smootherstep(t), 0.0);
    }
    if u <= contact {
        let t = (u - windup) / (contact - windup).max(1e-4);
        let p = t * t * (2.2 - 1.2 * t);
        let vel = (t * 1.4).min(1.0);
        return (1.0 + p * 0.62, vel);
    }
    if u <= follow {
        let t = (u - contact) / (follow - contact).max(1e-4);
        let p = 1.0 - (1.0 - t).powf(2.4);
        let vel = (1.0 - t * 1.15).max(0.0);
        return (1.62 + p * 0.42, vel);
    }
    let t = (u - follow) / (1.0 - follow).max(1e-4);
    (2.04 + smootherstep(t) * 0.96, 0.0)
}

/// Expand a `kind: "swing"` spec into dense per-frame curved-arc biomechanical keyframes.
pub fn expand_swing(clip: &Map<String, Value>) -> Result<Vec<Map<String, Value>>, AnimError> {
    let f_val = clip
        .get("frames")
        .ok_or_else(|| AnimError::msg("swing clip missing 'frames'"))?;
    let frames_i64 = parse_int_val(f_val, "frames")?;
    if frames_i64 <= 0 {
        return Err(AnimError::msg(format!(
            "'frames' must be positive (got {frames_i64})"
        )));
    }
    let frames = frames_i64 as usize;

    let windup_f = get_f64_or(clip, "windup_frac", 0.28)?;
    let contact_f = get_f64_or(clip, "contact_frac", 0.50)?;
    let follow_f = get_f64_or(clip, "follow_frac", 0.72)?;

    let guard_hand = get_vec3_or(clip, "guard_hand_r", [0.14, 0.28, 1.10])?;
    let guard_aim = norm3(get_vec3_or(clip, "guard_aim_r", [-0.30, 0.70, 0.64])?);
    let guard_twist = get_f64_or(clip, "guard_twist", 12.0)?;
    let guard_bend = get_f64_or(clip, "guard_bend", 10.0)?;
    let guard_drop = get_f64_or(clip, "guard_drop", 0.09)?;

    let arc_center = get_vec3_or(clip, "arc_center", [0.06, 0.08, 1.36])?;
    let arc_radius = get_f64_or(clip, "arc_radius", 0.56)?;
    let arc_start = get_f64_or(clip, "arc_start_deg", 108.0)?;
    let arc_end = get_f64_or(clip, "arc_end_deg", -94.0)?;
    let plane_roll = get_f64_or(clip, "plane_roll_deg", 0.0)?;
    let plane_pitch = get_f64_or(clip, "plane_pitch_deg", 0.0)?;
    let blade_lag_deg = get_f64_or(clip, "blade_lag_deg", 26.0)?;
    let blade_pitch_deg = get_f64_or(clip, "blade_pitch_deg", 6.0)?;
    let shoulder_drive = get_f64_or(clip, "shoulder_drive_deg", 16.0)?;

    let twist_windup = get_f64_or(clip, "twist_windup", 46.0)?;
    let twist_follow = get_f64_or(clip, "twist_follow", -44.0)?;
    let pelvis_windup = get_f64_or(clip, "pelvis_windup", twist_windup * 0.45)?;
    let pelvis_follow = get_f64_or(clip, "pelvis_follow", twist_follow * 0.45)?;
    let bend_windup = get_f64_or(clip, "bend_windup", 6.0)?;
    let bend_impact = get_f64_or(clip, "bend_impact", 20.0)?;
    let drop_windup = get_f64_or(clip, "drop_windup", 0.08)?;
    let drop_impact = get_f64_or(clip, "drop_impact", 0.14)?;
    let lunge_fwd = get_f64_or(clip, "lunge_fwd", 0.16)?;
    let lunge_foot = match clip.get("lunge_foot") {
        None | Some(Value::Null) => "R".to_string(),
        Some(v) => v
            .as_str()
            .ok_or_else(|| AnimError::msg(format!("lunge_foot: expected string (got {v})")))?
            .to_string(),
    };
    let elbow_lift = get_f64_or(clip, "elbow_lift", 0.24)?;

    let two_hand = get_opt_f64(clip, "two_handed_grip")?;
    let off_guard = get_opt_vec3(clip, "off_hand_guard")?;
    let off_peak = get_opt_vec3(clip, "off_hand_peak")?.or(off_guard);
    let off_aim = get_opt_vec3(clip, "off_aim")?;

    let (user_pole_r, user_pole_l) = match clip.get("elbow_pole") {
        None | Some(Value::Null) => (None, None),
        Some(v) => {
            let obj = v.as_object().ok_or_else(|| {
                AnimError::msg(format!("elbow_pole: expected JSON object (got {v})"))
            })?;
            let r = match obj.get("R") {
                None | Some(Value::Null) => None,
                Some(rv) => Some(parse_vec3_val(rv, "elbow_pole.R")?),
            };
            let l = match obj.get("L") {
                None | Some(Value::Null) => None,
                Some(lv) => Some(parse_vec3_val(lv, "elbow_pole.L")?),
            };
            (r, l)
        }
    };

    let sweep_dir = if arc_end >= arc_start { 1.0 } else { -1.0 };

    let eval_arc = |angle_deg: f64, extra_aim_deg: f64| -> ([f64; 3], [f64; 3]) {
        let rad = angle_deg.to_radians();
        let local_pt = [rad.sin() * arc_radius, rad.cos() * arc_radius, 0.0];
        let pt_rot = rot_vec(local_pt, plane_roll, plane_pitch, 0.0);
        let hand = [
            arc_center[0] + pt_rot[0],
            arc_center[1] + pt_rot[1],
            arc_center[2] + pt_rot[2],
        ];
        let aim_rad = (angle_deg + extra_aim_deg).to_radians();
        let local_aim = [
            aim_rad.sin(),
            aim_rad.cos(),
            blade_pitch_deg.to_radians().sin(),
        ];
        let aim = norm3(rot_vec(local_aim, plane_roll, plane_pitch, 0.0));
        (hand, aim)
    };

    let mut keys: Vec<Map<String, Value>> = Vec::with_capacity(frames + 1);
    for f in 0..=frames {
        let denom = frames.max(1) as f64;
        let u = (f as f64) / denom;
        let u_hip = if f < frames {
            ((f as f64 + 2.0) / denom).min(1.0)
        } else {
            1.0
        };
        let u_spine = if f < frames {
            ((f as f64 + 1.0) / denom).min(1.0)
        } else {
            1.0
        };

        let (stage_arm, whip_vel) = swing_progress(u, windup_f, contact_f, follow_f);
        let (stage_spine, _) = swing_progress(u_spine, windup_f, contact_f, follow_f);
        let (stage_hip, _) = swing_progress(u_hip, windup_f, contact_f, follow_f);

        let (hand_r, aim_r) = if stage_arm <= 1.0 {
            let (start_hand, start_aim) = eval_arc(arc_start, -sweep_dir * blade_lag_deg);
            (
                lerp3(guard_hand, start_hand, stage_arm),
                norm3(lerp3(guard_aim, start_aim, stage_arm)),
            )
        } else if stage_arm <= 2.04 {
            let s = (stage_arm - 1.0).min(1.04);
            let ang = lerp(arc_start, arc_end, s);
            let blade_offset = lerp(
                -sweep_dir * blade_lag_deg,
                sweep_dir * (blade_lag_deg * 0.85),
                smootherstep((s * 1.25).min(1.0)),
            );
            eval_arc(ang, blade_offset)
        } else {
            let t = ((stage_arm - 2.04) / 0.96).min(1.0);
            let (end_hand, end_aim) = eval_arc(arc_end, sweep_dir * (blade_lag_deg * 0.7));
            (
                lerp3(end_hand, guard_hand, t),
                norm3(lerp3(end_aim, guard_aim, t)),
            )
        };

        let (twist, bend) = if stage_spine <= 1.0 {
            (
                lerp(guard_twist, twist_windup, stage_spine),
                lerp(guard_bend, bend_windup, stage_spine),
            )
        } else if stage_spine <= 2.04 {
            let s = (stage_spine - 1.0).min(1.04);
            (
                lerp(twist_windup, twist_follow, s.min(1.0)),
                lerp(bend_windup, bend_impact, (s.min(1.0) * PI * 0.75).sin()),
            )
        } else {
            let t = ((stage_spine - 2.04) / 0.96).min(1.0);
            (
                lerp(twist_follow, guard_twist, t),
                lerp(bend_impact * 0.75, guard_bend, t),
            )
        };

        let (drop, lunge, p_twist, sh_yaw) = if stage_hip <= 1.0 {
            (
                lerp(guard_drop, drop_windup, stage_hip),
                lerp(0.0, -0.05, stage_hip),
                lerp(guard_twist * 0.35, pelvis_windup, stage_hip),
                lerp(0.0, shoulder_drive * (-sweep_dir), stage_hip),
            )
        } else if stage_hip <= 2.04 {
            let s = (stage_hip - 1.0).min(1.0);
            (
                lerp(drop_windup, drop_impact, smootherstep(s)),
                lerp(-0.05, lunge_fwd, smootherstep((s * 1.4).min(1.0))),
                lerp(pelvis_windup, pelvis_follow, s),
                lerp(
                    shoulder_drive * (-sweep_dir),
                    shoulder_drive * sweep_dir,
                    smootherstep((s * 1.15).min(1.0)),
                ),
            )
        } else {
            let t = ((stage_hip - 2.04) / 0.96).min(1.0);
            (
                lerp(drop_impact, guard_drop, t),
                lerp(lunge_fwd, 0.0, t),
                lerp(pelvis_follow, guard_twist * 0.35, t),
                lerp(shoulder_drive * sweep_dir, 0.0, t),
            )
        };

        let step_l = [
            -0.09,
            0.14 + if lunge_foot == "L" { lunge } else { 0.0 },
            0.0,
        ];
        let step_r = [
            0.10,
            -0.12 + if lunge_foot == "R" { lunge } else { 0.0 },
            0.0,
        ];

        let active_w = (((stage_arm - 0.15).max(0.0) / 1.95).min(1.0) * PI).sin();
        let elbow_r = match user_pole_r {
            Some(p) => [round4(p[0]), round4(p[1]), round4(p[2])],
            None => [
                round4(0.68 + hand_r[0] * 0.42),
                round4(-0.42 + hand_r[1] * 0.20),
                round4(1.18 + elbow_lift * active_w + (hand_r[2] - 1.25).max(0.0) * 0.65),
            ],
        };
        let elbow_l = match user_pole_l {
            Some(p) => [round4(p[0]), round4(p[1]), round4(p[2])],
            None => [
                round4(
                    -0.62
                        + if two_hand.is_some() {
                            -0.15 * active_w
                        } else {
                            0.0
                        },
                ),
                round4(
                    -0.45
                        + if two_hand.is_some() {
                            0.20 * active_w
                        } else {
                            0.0
                        },
                ),
                round4(
                    1.18 + if two_hand.is_some() {
                        elbow_lift * 0.85 * active_w
                    } else {
                        0.0
                    },
                ),
            ],
        };

        let mut key = Map::new();
        key.insert("f".into(), json!(f));
        key.insert(
            "hand_r".into(),
            json!([round4(hand_r[0]), round4(hand_r[1]), round4(hand_r[2])]),
        );
        key.insert(
            "aim_r".into(),
            json!([round4(aim_r[0]), round4(aim_r[1]), round4(aim_r[2])]),
        );
        key.insert("drop".into(), json!(round4(drop)));
        key.insert("shift".into(), json!([0.0, round4(lunge * 0.58)]));
        key.insert("pelvis_twist".into(), json!(round2(p_twist)));
        key.insert(
            "pelvis_roll".into(),
            json!(round2(whip_vel * sweep_dir * -4.0)),
        );
        key.insert("bend".into(), json!(round2(bend)));
        key.insert("twist".into(), json!(round2(twist)));
        key.insert("lean".into(), json!(round2(whip_vel * sweep_dir * -7.5)));
        key.insert("head_yaw".into(), json!(round2(-(twist + p_twist) * 0.72)));
        key.insert("shoulder_yaw_r".into(), json!(round2(sh_yaw)));
        key.insert("elbow".into(), json!({"R": elbow_r, "L": elbow_l}));
        key.insert(
            "step".into(),
            json!({
                "L": [round4(step_l[0]), round4(step_l[1]), round4(step_l[2])],
                "R": [round4(step_r[0]), round4(step_r[1]), round4(step_r[2])],
            }),
        );
        key.insert("ease".into(), json!("linear"));

        if let Some(th) = two_hand {
            key.insert("two_handed_grip".into(), json!(th));
        } else if let Some(og) = off_guard {
            let op = off_peak.unwrap_or(og);
            let t_off = (((stage_arm - 0.5).max(0.0) / 1.5).min(1.0) * PI).sin();
            let hl = lerp3(og, op, t_off);
            key.insert(
                "hand_l".into(),
                json!([round4(hl[0]), round4(hl[1]), round4(hl[2])]),
            );
            if let Some(oa) = off_aim {
                key.insert("aim_l".into(), json!([oa[0], oa[1], oa[2]]));
            }
        }
        keys.push(key);
    }

    Ok(keys)
}

/// Validate and normalize a single clip definition.
pub fn expand_clip(
    clip: &Value,
    poses: Option<&BTreeMap<String, BTreeMap<String, Value>>>,
    fps: usize,
    base_dir: Option<&Path>,
    prior_clips: Option<&BTreeSet<String>>,
) -> Result<Value, AnimError> {
    let obj = clip
        .as_object()
        .ok_or_else(|| AnimError::msg("each clip must be a JSON object"))?;
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_string();
    if name.is_empty() {
        return Err(AnimError::msg("clip is missing a non-empty 'name'"));
    }

    let kind_str = match obj.get("kind") {
        None => "poses",
        Some(v) => v.as_str().ok_or_else(|| {
            let mut sorted_kinds = VALID_KINDS;
            sorted_kinds.sort_unstable();
            AnimError::msg(format!(
                "clip {name:?}: invalid kind {v}; expected one of {sorted_kinds:?}"
            ))
        })?,
    };
    let kind = ClipKind::parse_str(kind_str).ok_or_else(|| {
        let mut sorted_kinds = VALID_KINDS;
        sorted_kinds.sort_unstable();
        AnimError::msg(format!(
            "clip {name:?}: invalid kind {kind_str:?}; expected one of {sorted_kinds:?}"
        ))
    })?;

    check_keys(
        obj,
        clip_keys_for_kind(kind),
        &format!("clip {name:?} ({kind_str})"),
    )?;

    let frames_i64 = match obj.get("frames") {
        None | Some(Value::Null) => 0,
        Some(v) => parse_int_val(v, &format!("clip {name:?}.frames"))?,
    };
    if frames_i64 <= 0 {
        return Err(AnimError::msg(format!(
            "clip {name:?}: 'frames' must be positive (got {frames_i64})"
        )));
    }
    let frames = frames_i64 as usize;

    let rm_str = match obj.get("root_motion") {
        None => "in_place",
        Some(v) => v.as_str().ok_or_else(|| {
            let mut sorted_rm = VALID_ROOT_MOTION;
            sorted_rm.sort_unstable();
            AnimError::msg(format!(
                "clip {name:?}: invalid root_motion {v}; expected {sorted_rm:?}"
            ))
        })?,
    };
    let root_motion = RootMotion::parse_str(rm_str).ok_or_else(|| {
        let mut sorted_rm = VALID_ROOT_MOTION;
        sorted_rm.sort_unstable();
        AnimError::msg(format!(
            "clip {name:?}: invalid root_motion {rm_str:?}; expected {sorted_rm:?}"
        ))
    })?;

    let mut out = obj.clone();
    out.insert("name".into(), json!(name));
    out.insert("kind".into(), json!(kind.as_str()));
    out.insert("frames".into(), json!(frames));
    let default_loop = matches!(kind, ClipKind::Cycle | ClipKind::Additive);
    out.insert(
        "loop".into(),
        json!(get_bool_or(obj, "loop", default_loop)?),
    );
    out.insert(
        "level_feet".into(),
        json!(get_bool_or(obj, "level_feet", true)?),
    );
    out.insert("root_motion".into(), json!(root_motion.as_str()));
    out.insert(
        "keep_all_locations".into(),
        json!(get_bool_or(obj, "keep_all_locations", false)?),
    );
    let events = validate_events(obj.get("events"), frames, fps, &name)?;
    out.insert(
        "events".into(),
        serde_json::to_value(&events).expect("EventSpec serialization cannot fail"),
    );

    match kind {
        ClipKind::Cycle => {
            let keys = expand_cycle(&out)?;
            out.insert(
                "keys".into(),
                Value::Array(keys.into_iter().map(Value::Object).collect()),
            );
        }
        ClipKind::Swing => {
            let keys = expand_swing(&out)?;
            out.insert(
                "keys".into(),
                Value::Array(keys.into_iter().map(Value::Object).collect()),
            );
        }
        ClipKind::Additive => {}
        ClipKind::Retarget => {
            let src_raw = obj
                .get("source")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    AnimError::msg(format!(
                        "clip {name:?} (retarget): missing required 'source' path"
                    ))
                })?;
            out.insert(
                "source".into(),
                json!(resolve_relative_path(src_raw, base_dir)),
            );

            let preset = match obj.get("preset") {
                None | Some(Value::Null) => "universal",
                Some(v) => v.as_str().ok_or_else(|| {
                    AnimError::msg(format!(
                        "clip {name:?}: 'preset' must be a string (got {v})"
                    ))
                })?,
            };
            let mut src_map = retarget_preset(preset).ok_or_else(|| {
                AnimError::msg(format!(
                    "clip {name:?}: unknown retarget preset {preset:?}; allowed: [\"mixamo\", \"rigify\", \"universal\"]"
                ))
            })?;
            if let Some(sbm) = obj.get("source_bone_map")
                && !sbm.is_null()
            {
                let sbm_obj = sbm.as_object().ok_or_else(|| {
                    AnimError::msg(format!(
                        "clip {name:?}: 'source_bone_map' must be an object"
                    ))
                })?;
                for (k, v) in sbm_obj {
                    let vs = v.as_str().ok_or_else(|| {
                        AnimError::msg(format!(
                            "clip {name:?}: source_bone_map[{k:?}] must be a string"
                        ))
                    })?;
                    src_map.insert(k.clone(), vs.to_string());
                }
            }
            out.insert("preset".into(), json!(preset));
            out.insert("resolved_source_map".into(), json!(src_map));

            let loop_blend = match obj.get("loop_blend_frames") {
                None | Some(Value::Null) => 0,
                Some(v) => parse_int_val(v, &format!("clip {name:?}.loop_blend_frames"))?.max(0),
            };
            out.insert("loop_blend_frames".into(), json!(loop_blend));
            out.insert(
                "foot_lock".into(),
                json!(get_bool_or(obj, "foot_lock", false)?),
            );
            if let Some(sc_val) = obj.get("speed_curve")
                && !sc_val.is_null()
            {
                let arr = sc_val.as_array().ok_or_else(|| {
                    AnimError::msg(format!(
                        "clip {name:?}: 'speed_curve' must be a list of >= 2 [u, v] pairs"
                    ))
                })?;
                if arr.len() < 2 {
                    return Err(AnimError::msg(format!(
                        "clip {name:?}: 'speed_curve' must be a list of >= 2 [u, v] pairs"
                    )));
                }
                let mut pairs = Vec::with_capacity(arr.len());
                for (i, pt) in arr.iter().enumerate() {
                    let p_arr = pt.as_array().ok_or_else(|| {
                        AnimError::msg(format!(
                            "clip {name:?}: speed_curve[{i}] must be a [u, v] pair"
                        ))
                    })?;
                    if p_arr.len() != 2 {
                        return Err(AnimError::msg(format!(
                            "clip {name:?}: speed_curve[{i}] must have 2 numbers"
                        )));
                    }
                    let u = parse_f64_val(&p_arr[0], &format!("speed_curve[{i}][0]"))?;
                    let v = parse_f64_val(&p_arr[1], &format!("speed_curve[{i}][1]"))?;
                    pairs.push([u, v]);
                }
                out.insert("speed_curve".into(), json!(pairs));
            }
        }
        ClipKind::Compose => {
            let empty_set = BTreeSet::new();
            let known = prior_clips.unwrap_or(&empty_set);
            let base_name = obj
                .get("base")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            if base_name.is_empty() || !known.contains(base_name) {
                let avail: Vec<&str> = known.iter().map(String::as_str).collect();
                return Err(AnimError::msg(format!(
                    "clip {name:?} (compose): 'base' ({base_name:?}) must name an earlier clip in 'clips'; available: {avail:?}"
                )));
            }
            let raw_layers = obj
                .get("layers")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty())
                .ok_or_else(|| {
                    AnimError::msg(format!(
                        "clip {name:?} (compose): requires a non-empty 'layers' list"
                    ))
                })?;

            let mut resolved_layers = Vec::with_capacity(raw_layers.len());
            for (idx, lyr) in raw_layers.iter().enumerate() {
                let lyr_obj = lyr.as_object().ok_or_else(|| {
                    AnimError::msg(format!("clip {name:?} layer[{idx}]: must be a JSON object"))
                })?;
                check_keys(
                    lyr_obj,
                    &COMPOSE_LAYER_KEYS,
                    &format!("clip {name:?} layer[{idx}]"),
                )?;
                let lclip = lyr_obj
                    .get("clip")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("");
                if lclip.is_empty() || !known.contains(lclip) {
                    let avail: Vec<&str> = known.iter().map(String::as_str).collect();
                    return Err(AnimError::msg(format!(
                        "clip {name:?} layer[{idx}]: 'clip' ({lclip:?}) must name an earlier clip in 'clips'; available: {avail:?}"
                    )));
                }

                let bones: Vec<String> = match lyr_obj.get("mask") {
                    None => bone_mask("upper_body")
                        .unwrap_or_default()
                        .iter()
                        .map(|s| (*s).to_string())
                        .collect(),
                    Some(Value::String(mname)) => match bone_mask(mname) {
                        Some(b) => b.iter().map(|s| (*s).to_string()).collect(),
                        None => {
                            let masks: Vec<String> = bone_masks_map().into_keys().collect();
                            return Err(AnimError::msg(format!(
                                "clip {name:?} layer[{idx}]: unknown bone mask {mname:?}; allowed: {masks:?}"
                            )));
                        }
                    },
                    Some(Value::Array(arr)) if !arr.is_empty() => {
                        let mut bs = Vec::with_capacity(arr.len());
                        for item in arr {
                            let s = item.as_str().ok_or_else(|| {
                                AnimError::msg(format!(
                                    "clip {name:?} layer[{idx}]: mask bone names must be strings"
                                ))
                            })?;
                            bs.push(s.to_string());
                        }
                        bs
                    }
                    _ => {
                        return Err(AnimError::msg(format!(
                            "clip {name:?} layer[{idx}]: 'mask' must be a preset name or non-empty bone list"
                        )));
                    }
                };

                let mode_str = match lyr_obj.get("mode") {
                    None | Some(Value::Null) => "override",
                    Some(v) => v.as_str().unwrap_or(""),
                };
                let mode = LayerMode::parse_str(mode_str).ok_or_else(|| {
                    let mut sorted_modes = VALID_LAYER_MODES;
                    sorted_modes.sort_unstable();
                    AnimError::msg(format!(
                        "clip {name:?} layer[{idx}]: invalid mode {mode_str:?}; expected {sorted_modes:?}"
                    ))
                })?;

                let weight = get_f64_or(lyr_obj, "weight", 1.0)?;
                if !(0.0..=1.0).contains(&weight) {
                    return Err(AnimError::msg(format!(
                        "clip {name:?} layer[{idx}]: weight must be in [0, 1] (got {weight})"
                    )));
                }

                resolved_layers.push(json!({
                    "clip": lclip,
                    "bones": bones,
                    "weight": weight,
                    "mode": mode.as_str(),
                }));
            }
            out.insert("base".into(), json!(base_name));
            out.insert("layers".into(), Value::Array(resolved_layers));
            let loop_blend = match obj.get("loop_blend_frames") {
                None | Some(Value::Null) => 0,
                Some(v) => parse_int_val(v, &format!("clip {name:?}.loop_blend_frames"))?.max(0),
            };
            out.insert("loop_blend_frames".into(), json!(loop_blend));
        }
        ClipKind::Poses => {
            let keys = obj
                .get("keys")
                .and_then(Value::as_array)
                .filter(|a| a.len() >= 2)
                .ok_or_else(|| {
                    AnimError::msg(format!(
                        "clip {name:?}: 'poses' clip requires at least 2 keyframes"
                    ))
                })?;
            let empty_poses = BTreeMap::new();
            let pose_lib = poses.unwrap_or(&empty_poses);
            let mut resolved_keys: Vec<Value> = Vec::with_capacity(keys.len());
            let mut prev_f: i64 = -1;

            for k in keys {
                let kobj = k.as_object().ok_or_else(|| {
                    AnimError::msg(format!(
                        "clip {name:?}: each keyframe must be a JSON object"
                    ))
                })?;
                check_keys(kobj, &KEYFRAME_KEYS, &format!("clip {name:?} keyframe"))?;
                let f_val = kobj.get("f").ok_or_else(|| {
                    AnimError::msg(format!("clip {name:?}: keyframe is missing 'f'"))
                })?;
                let f = parse_int_val(f_val, &format!("clip {name:?} keyframe.f"))?;
                if f < 0 || f > frames as i64 {
                    return Err(AnimError::msg(format!(
                        "clip {name:?}: keyframe f={f} outside [0, {frames}]"
                    )));
                }
                if f <= prev_f {
                    return Err(AnimError::msg(format!(
                        "clip {name:?}: keyframes must be strictly increasing (f={f} after {prev_f})"
                    )));
                }

                let mut merged = Map::new();
                if let Some(pose_val) = kobj.get("pose") {
                    let pname = pose_val.as_str().ok_or_else(|| {
                        AnimError::msg(format!(
                            "clip {name:?} f={f}: 'pose' must be a string (got {pose_val})"
                        ))
                    })?;
                    let preset = pose_lib.get(pname).ok_or_else(|| {
                        let defined: Vec<&str> = pose_lib.keys().map(String::as_str).collect();
                        AnimError::msg(format!(
                            "clip {name:?} f={f}: unknown pose {pname:?}; defined poses: {defined:?}"
                        ))
                    })?;
                    for (pk, pv) in preset {
                        merged.insert(pk.clone(), pv.clone());
                    }
                }
                for (kk, kv) in kobj {
                    if kk != "pose" {
                        merged.insert(kk.clone(), kv.clone());
                    }
                }
                let ease = match merged.get("ease") {
                    None => "smooth",
                    Some(v) => v.as_str().unwrap_or(""),
                };
                if !VALID_EASES.contains(&ease) {
                    let mut sorted_eases = VALID_EASES;
                    sorted_eases.sort_unstable();
                    return Err(AnimError::msg(format!(
                        "clip {name:?} f={f}: invalid ease {ease:?}; expected {sorted_eases:?}"
                    )));
                }
                prev_f = f;
                resolved_keys.push(Value::Object(merged));
            }
            out.insert("keys".into(), Value::Array(resolved_keys));
        }
    }

    Ok(Value::Object(out))
}

/// Validate and resolve a full animation bundle JSON spec.
pub fn validate_anim_spec(
    spec: &Value,
    base_dir: Option<&Path>,
    rig_override: Option<&str>,
) -> Result<ValidatedAnimSpec, AnimError> {
    let obj = spec
        .as_object()
        .ok_or_else(|| AnimError::msg("animation spec must be a JSON object"))?;
    check_keys(obj, &TOP_LEVEL_KEYS, "animation spec")?;

    let name = match obj.get("name") {
        None | Some(Value::Null) => "animations".to_string(),
        Some(v) => v
            .as_str()
            .ok_or_else(|| AnimError::msg(format!("'name' must be a string (got {v})")))?
            .to_string(),
    };
    let family = match obj.get("family") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_str()
                .ok_or_else(|| AnimError::msg(format!("'family' must be a string (got {v})")))?
                .to_string(),
        ),
    };
    let brief = obj.get("brief").filter(|v| !v.is_null()).cloned();
    let lineage = obj.get("lineage").filter(|v| !v.is_null()).cloned();

    let fps_i64 = match obj.get("fps") {
        None | Some(Value::Null) => 30,
        Some(v) => parse_int_val(v, "fps")?,
    };
    if fps_i64 <= 0 {
        return Err(AnimError::msg(format!(
            "fps must be positive (got {fps_i64})"
        )));
    }
    let fps = fps_i64 as usize;

    let rig = if let Some(ov) = rig_override.filter(|s| !s.trim().is_empty()) {
        normalize_path(Path::new(ov)).to_string_lossy().into_owned()
    } else {
        let rig_raw = obj
            .get("rig")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| AnimError::msg("animation spec must define 'rig' (or pass --rig)"))?;
        resolve_relative_path(rig_raw, base_dir)
    };

    let mut bone_map = default_bone_map();
    if let Some(bm_val) = obj.get("bone_map")
        && !bm_val.is_null()
    {
        let bm_obj = bm_val
            .as_object()
            .ok_or_else(|| AnimError::msg("'bone_map' must be a JSON object"))?;
        for (k, v) in bm_obj {
            let s = v.as_str().ok_or_else(|| {
                AnimError::msg(format!("bone_map[{k:?}] must be a string (got {v})"))
            })?;
            bone_map.insert(k.clone(), s.to_string());
        }
    }

    let poses = validate_poses(obj.get("poses"))?;

    let mut props: Vec<PropSpec> = Vec::new();
    if let Some(props_val) = obj.get("props")
        && !props_val.is_null()
    {
        let arr = props_val
            .as_array()
            .ok_or_else(|| AnimError::msg("'props' must be a list"))?;
        for (idx, p) in arr.iter().enumerate() {
            let mut prop: PropSpec = serde_json::from_value(p.clone())
                .map_err(|e| AnimError::msg(format!("props[{idx}]: invalid prop entry ({e})")))?;
            if prop.path.trim().is_empty() {
                return Err(AnimError::msg(format!(
                    "props[{idx}]: missing non-empty 'path'"
                )));
            }
            prop.path = resolve_relative_path(&prop.path, base_dir);
            props.push(prop);
        }
    }

    let mut armor: Vec<String> = Vec::new();
    if let Some(armor_val) = obj.get("armor")
        && !armor_val.is_null()
    {
        let arr = armor_val
            .as_array()
            .ok_or_else(|| AnimError::msg("'armor' must be a list"))?;
        for (idx, a) in arr.iter().enumerate() {
            let raw_path = match a {
                Value::String(s) => s.as_str(),
                Value::Object(m) => m.get("path").and_then(Value::as_str).ok_or_else(|| {
                    AnimError::msg(format!("armor[{idx}]: object missing string 'path'"))
                })?,
                _ => {
                    return Err(AnimError::msg(format!(
                        "armor[{idx}]: expected string or {{\"path\": ...}}"
                    )));
                }
            };
            if raw_path.trim().is_empty() {
                return Err(AnimError::msg(format!(
                    "armor[{idx}]: path must be non-empty"
                )));
            }
            armor.push(resolve_relative_path(raw_path, base_dir));
        }
    }

    let clips_raw = obj
        .get("clips")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| AnimError::msg("animation spec must define a non-empty 'clips' list"))?;

    let mut seen = BTreeSet::new();
    let mut expanded = Vec::with_capacity(clips_raw.len());
    for c in clips_raw {
        let ec = expand_clip(c, Some(&poses), fps, base_dir, Some(&seen))?;
        let cname = ec
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        if !seen.insert(cname.clone()) {
            return Err(AnimError::msg(format!("duplicate clip name {cname:?}")));
        }
        expanded.push(ec);
    }

    Ok(ValidatedAnimSpec {
        name,
        family,
        brief,
        lineage,
        rig,
        fps,
        bone_map,
        props,
        armor,
        poses,
        clips: expanded,
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipCheckSummary {
    pub name: String,
    pub kind: String,
    pub frames: usize,
    pub duration_s: f64,
    #[serde(rename = "loop")]
    pub loop_clip: bool,
    pub root_motion: String,
    pub keys: usize,
    pub events: Vec<EventSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimCheckSummary {
    pub ok: bool,
    pub name: String,
    pub fps: usize,
    pub rig: String,
    pub rig_exists: bool,
    pub poses: Vec<String>,
    pub clips: Vec<ClipCheckSummary>,
}

/// Pure validation and summary of an animation spec (filesystem existence injected via callback).
pub fn check_anim_spec(
    spec: &Value,
    base_dir: Option<&Path>,
    rig_override: Option<&str>,
    mut file_exists: impl FnMut(&str) -> bool,
) -> Result<AnimCheckSummary, AnimError> {
    let validated = validate_anim_spec(spec, base_dir, rig_override)?;
    let fps = validated.fps;
    let mut clips_summary = Vec::with_capacity(validated.clips.len());
    for c in &validated.clips {
        let obj = c.as_object().expect("expanded clip is an object");
        let name = obj["name"].as_str().unwrap_or_default().to_string();
        let kind = obj["kind"].as_str().unwrap_or_default().to_string();
        let frames = obj["frames"].as_u64().unwrap_or(0) as usize;
        let loop_clip = obj["loop"].as_bool().unwrap_or(false);
        let root_motion = obj["root_motion"]
            .as_str()
            .unwrap_or("in_place")
            .to_string();
        let keys = obj
            .get("keys")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        let events: Vec<EventSpec> = obj
            .get("events")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| AnimError::msg(format!("internal event decode error: {e}")))?
            .unwrap_or_default();

        clips_summary.push(ClipCheckSummary {
            name,
            kind,
            frames,
            duration_s: round3((frames as f64) / (fps as f64)),
            loop_clip,
            root_motion,
            keys,
            events,
        });
    }

    let rig_exists = file_exists(&validated.rig);
    let poses: Vec<String> = validated.poses.keys().cloned().collect();

    Ok(AnimCheckSummary {
        ok: true,
        name: validated.name,
        fps,
        rig: validated.rig,
        rig_exists,
        poses,
        clips: clips_summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn validates_examples_anim_basic_verbatim() {
        let raw: Value = serde_json::from_str(include_str!("../../../../examples/anim_basic.json"))
            .expect("examples/anim_basic.json parses");
        let validated = validate_anim_spec(&raw, Some(Path::new("examples")), None).unwrap();
        assert_eq!(validated.name, "basic_moves");
        assert_eq!(validated.fps, 30);
        assert_eq!(validated.clips.len(), 2);

        // Guard_Idle (poses) merged preset + override
        let idle = validated.clips[0].as_object().unwrap();
        assert_eq!(idle["kind"], "poses");
        let idle_keys = idle["keys"].as_array().unwrap();
        assert_eq!(idle_keys.len(), 3);
        assert!(idle_keys[0].get("pose").is_none());
        assert_eq!(idle_keys[0]["drop"], json!(0.04));
        assert_eq!(idle_keys[1]["drop"], json!(0.06));
        assert_eq!(idle_keys[1]["twist"], json!(-10.0));

        // Walk_Loop (cycle) expanded 16-phase loop + sorted events
        let walk = validated.clips[1].as_object().unwrap();
        assert_eq!(walk["kind"], "cycle");
        let walk_keys = walk["keys"].as_array().unwrap();
        assert_eq!(walk_keys.len(), 17);
        assert_eq!(walk_keys[0]["f"], json!(0));
        assert_eq!(walk_keys[16]["f"], json!(30));
        assert_eq!(walk_keys[0]["step"], walk_keys[16]["step"]);
        assert_eq!(walk_keys[0]["drop"], walk_keys[16]["drop"]);

        let summary = check_anim_spec(&raw, Some(Path::new("examples")), None, |_| false).unwrap();
        assert!(summary.ok);
        assert_eq!(summary.clips[1].events.len(), 2);
        assert_eq!(summary.clips[1].events[1].frame, 15);
        assert!((summary.clips[1].events[1].time_s - 0.5).abs() < 1e-9);
        assert!((summary.clips[1].events[1].fraction - 0.5).abs() < 1e-9);
    }

    #[test]
    fn expands_all_six_clip_kinds_and_preserves_props_armor() {
        let raw = json!({
            "name": "all_kinds",
            "rig": "hero.glb",
            "fps": 30,
            "poses": {
                "ready": {"drop": 0.05, "twist": -8.0, "hand_r": [0.25, 0.35, 1.15]}
            },
            "props": [
                {
                    "path": "props/sword.glb",
                    "bone": "socket_hand_r",
                    "offset": [0.0, 0.01, 0.02],
                    "rot_deg": [0.0, 0.0, 90.0],
                    "scale": 1.15
                }
            ],
            "armor": ["armor/helm.glb", {"path": "armor/chest.glb"}],
            "clips": [
                {
                    "name": "Idle",
                    "kind": "poses",
                    "frames": 24,
                    "loop": true,
                    "keys": [{"f": 0, "pose": "ready"}, {"f": 24, "pose": "ready"}]
                },
                {
                    "name": "Run",
                    "kind": "cycle",
                    "frames": 24,
                    "stride_length": 0.62,
                    "carry_hand_r": [0.30, 0.20, 1.15],
                    "carry_aim_r": [0.15, 0.85, 0.45],
                    "two_handed_grip": 0.22
                },
                {
                    "name": "Slash",
                    "kind": "swing",
                    "frames": 20,
                    "arc_center": [0.0, 0.08, 1.15],
                    "arc_radius": 0.36,
                    "arc_start_deg": 75.0,
                    "arc_end_deg": -70.0,
                    "two_handed_grip": 0.18,
                    "elbow_pole": {"R": [0.9, 0.0, 1.4], "L": [-0.9, 0.0, 1.4]}
                },
                {
                    "name": "Exhausted",
                    "kind": "additive",
                    "frames": 24,
                    "spine_bend": 14.0,
                    "breath_amp": 3.5
                },
                {
                    "name": "Mocap_Run",
                    "kind": "retarget",
                    "source": "mocap/run.bvh",
                    "preset": "mixamo",
                    "frames": 24,
                    "loop": true,
                    "loop_blend_frames": 4,
                    "foot_lock": true,
                    "speed_curve": [[0.0, 0.0], [0.5, 0.35], [1.0, 1.0]]
                },
                {
                    "name": "Run_Exhausted",
                    "kind": "compose",
                    "base": "Run",
                    "frames": 24,
                    "loop": true,
                    "layers": [
                        {"clip": "Exhausted", "mask": "upper_body", "weight": 0.75, "mode": "additive"}
                    ]
                }
            ]
        });

        let val = validate_anim_spec(&raw, None, None).unwrap();
        assert_eq!(val.clips.len(), 6);
        assert_eq!(val.props[0].bone.as_deref(), Some("socket_hand_r"));
        assert_eq!(val.props[0].scale, Some(1.15));
        assert_eq!(val.armor, vec!["armor/helm.glb", "armor/chest.glb"]);

        // Cycle loop closure & carry
        let run_keys = val.clips[1]["keys"].as_array().unwrap();
        assert!(run_keys.len() >= 13);
        assert_eq!(run_keys[0]["f"], json!(0));
        assert_eq!(run_keys.last().unwrap()["f"], json!(24));
        assert_eq!(run_keys[0]["hand_r"], run_keys.last().unwrap()["hand_r"]);
        assert_eq!(run_keys[0]["two_handed_grip"], json!(0.22));

        // Swing arc & elbow_pole override (PC-23)
        let slash_keys = val.clips[2]["keys"].as_array().unwrap();
        assert_eq!(slash_keys.len(), 21);
        assert!(slash_keys[10]["hand_r"][1].as_f64().unwrap() > 0.36);
        assert_eq!(slash_keys[0]["hand_r"], slash_keys[20]["hand_r"]);
        for k in slash_keys {
            assert_eq!(k["elbow"]["R"], json!([0.9, 0.0, 1.4]));
            assert_eq!(k["elbow"]["L"], json!([-0.9, 0.0, 1.4]));
        }

        // Retarget preset resolution
        assert_eq!(
            val.clips[4]["resolved_source_map"]["mixamorig:Hips"],
            "pelvis"
        );
        assert_eq!(val.clips[4]["foot_lock"], true);

        // Compose mask resolution
        let layer_bones = val.clips[5]["layers"][0]["bones"].as_array().unwrap();
        assert!(layer_bones.iter().any(|b| b == "spine_01"));
        assert!(!layer_bones.iter().any(|b| b == "thigh_l"));
    }

    #[test]
    fn time_warp_and_events_sorting() {
        let curve = [[0.0, 0.0], [0.5, 0.25], [1.0, 1.0]];
        assert!((eval_time_warp(0.0, Some(&curve)) - 0.0).abs() < 1e-12);
        assert!((eval_time_warp(0.25, Some(&curve)) - 0.125).abs() < 1e-12);
        assert!((eval_time_warp(0.5, Some(&curve)) - 0.25).abs() < 1e-12);
        assert!((eval_time_warp(0.75, Some(&curve)) - 0.625).abs() < 1e-12);
        assert!((eval_time_warp(1.0, Some(&curve)) - 1.0).abs() < 1e-12);
        assert!((eval_time_warp(0.4, None) - 0.4).abs() < 1e-12);

        let raw = json!({
            "rig": "r.glb",
            "fps": 30,
            "clips": [{
                "name": "Slash",
                "kind": "swing",
                "frames": 30,
                "events": [
                    {"frame": 15, "name": "hit_end"},
                    {"frame": 9, "name": "z_after"},
                    {"frame": 9, "name": "a_first", "data": {"damage_scale": 1.0}}
                ]
            }]
        });
        let val = validate_anim_spec(&raw, None, None).unwrap();
        let evs = val.clips[0]["events"].as_array().unwrap();
        assert_eq!(evs[0]["frame"], json!(9));
        assert_eq!(evs[0]["name"], "a_first");
        assert_eq!(evs[0]["time_s"], json!(0.3));
        assert_eq!(evs[0]["fraction"], json!(0.3));
        assert_eq!(evs[1]["frame"], json!(9));
        assert_eq!(evs[1]["name"], "z_after");
        assert_eq!(evs[2]["frame"], json!(15));
    }

    #[test]
    fn strict_schema_rejects_unknown_keys_and_bad_clips() {
        let err = validate_anim_spec(
            &json!({
                "rig": "r.glb",
                "bogus_top": 1,
                "clips": [{"name": "A", "kind": "additive", "frames": 10}]
            }),
            None,
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("unknown key(s)"));

        let err = validate_anim_spec(
            &json!({
                "rig": "r.glb",
                "clips": [{"name": "Walk", "kind": "cycle", "frames": 24, "stride": 0.7}]
            }),
            None,
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("stride"));

        let err = validate_anim_spec(
            &json!({
                "rig": "r.glb",
                "clips": [{
                    "name": "Guard",
                    "kind": "poses",
                    "frames": 20,
                    "keys": [{"f": 0, "pelvis_drop": 0.05}, {"f": 20, "drop": 0.05}]
                }]
            }),
            None,
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("pelvis_drop"));

        let err = validate_anim_spec(
            &json!({
                "rig": "r.glb",
                "clips": [{"name": "Bad", "kind": "poses", "frames": 10, "keys": [{"f": 5}, {"f": 5}]}]
            }),
            None,
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("strictly increasing"));

        let err = validate_anim_spec(
            &json!({
                "rig": "r.glb",
                "clips": [
                    {"name": "A", "kind": "additive", "frames": 12},
                    {"name": "A", "kind": "additive", "frames": 12}
                ]
            }),
            None,
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("duplicate clip name"));

        let err = validate_anim_spec(
            &json!({
                "rig": "r.glb",
                "clips": [{"name": "Walk", "kind": "cycle", "frames": 24, "root_motion": "teleport"}]
            }),
            None,
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("invalid root_motion"));
    }
}
