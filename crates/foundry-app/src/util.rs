//! Shared filesystem, path, JSON, and string helpers for `foundry-app` and `foundry-cli`.

use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

use serde::Serialize;

/// Lexically collapse `.` / `..` components and strip Windows extended-length verbatim prefixes (`\\?\`).
pub fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(pr) => {
                let s = pr.as_os_str().to_string_lossy();
                if let Some(stripped) = s.strip_prefix(r"\\?\UNC\") {
                    out.push(format!(r"\\{stripped}"));
                } else if let Some(stripped) = s.strip_prefix(r"\\?\") {
                    out.push(stripped);
                } else {
                    out.push(pr.as_os_str());
                }
            }
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            Component::Normal(c) => out.push(c),
        }
    }
    out
}

/// Resolve a path against the current working directory and lexically collapse `.` / `..`,
/// stripping Windows extended-length verbatim prefixes (`\\?\`).
pub fn absolutize_path(p: &Path) -> PathBuf {
    if p.is_absolute() {
        normalize_path(p)
    } else {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        normalize_path(&cwd.join(p))
    }
}

/// Return a UTF-8 safe slice containing at most the last `max_chars` Unicode scalar values of `s`.
pub fn tail_chars(s: &str, max_chars: usize) -> &str {
    if max_chars == 0 {
        return "";
    }
    let total = s.chars().count();
    if total <= max_chars {
        return s;
    }
    let skip = total - max_chars;
    match s.char_indices().nth(skip) {
        Some((idx, _)) => &s[idx..],
        None => s,
    }
}

/// Serialize `value` as pretty-printed JSON and write it to `path`.
pub fn write_json_pretty<T: Serialize>(path: &Path, value: &T) -> io::Result<()> {
    let txt = serde_json::to_string_pretty(value)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    fs::write(path, txt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_chars_handles_multibyte_and_zero() {
        assert_eq!(tail_chars("hello", 0), "");
        assert_eq!(tail_chars("hello", 3), "llo");
        assert_eq!(tail_chars("hello", 10), "hello");
        assert_eq!(tail_chars("héllo🦀!", 3), "o🦀!");
    }

    #[test]
    fn absolutize_collapses_dots() {
        let p = absolutize_path(Path::new("a/b/../c/./d"));
        assert!(p.is_absolute());
        assert!(p.ends_with(Path::new("a/c/d")));
    }
}
