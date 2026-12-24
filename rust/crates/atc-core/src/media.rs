//! Pure-Rust PNG/JPEG EXIF & text metadata stripper and content-addressed media sidecar.
//!
//! Faithful port of `src/media.py`.

use base64::engine::general_purpose::STANDARD as B64_STD;
use base64::Engine;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

pub const MAX_MEDIA_BYTES_DEFAULT: usize = 4 * 1024 * 1024;

static DATA_IMAGE_URI_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)data:(image/(?:png|jpeg|jpg|webp|gif));base64,([A-Za-z0-9+/=]{24,})")
        .expect("valid data image uri regex")
});

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MediaManifestEntry {
    pub sha256: String,
    pub media_ref: String,
    pub media_type: String,
    pub size_bytes: usize,
}

fn mime_to_ext(mime: &str) -> &'static str {
    match mime {
        "image/png" => "png",
        "image/jpeg" | "image/jpg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        _ => "bin",
    }
}

pub fn detect_image_mime(raw: &[u8]) -> Option<&'static str> {
    if raw.len() < 12 {
        return None;
    }
    if &raw[..8] == b"\x89PNG\r\n\x1a\n" {
        return Some("image/png");
    }
    if &raw[..3] == b"\xff\xd8\xff" {
        return Some("image/jpeg");
    }
    if &raw[..4] == b"RIFF" && &raw[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    if &raw[..6] == b"GIF87a" || &raw[..6] == b"GIF89a" {
        return Some("image/gif");
    }
    None
}

pub fn strip_image_metadata(raw: &[u8], mime: &str) -> Vec<u8> {
    if mime == "image/png" && raw.len() >= 8 && &raw[..8] == b"\x89PNG\r\n\x1a\n" {
        let mut out = Vec::with_capacity(raw.len());
        out.extend_from_slice(&raw[..8]);
        let mut pos = 8usize;
        let n = raw.len();
        while pos + 12 <= n {
            let length = u32::from_be_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]])
                as usize;
            let ctype = &raw[pos + 4..pos + 8];
            let Some(chunk_end) = pos.checked_add(12).and_then(|v| v.checked_add(length)) else {
                return raw.to_vec();
            };
            if chunk_end > n {
                return raw.to_vec();
            }
            let drop = matches!(ctype, b"tEXt" | b"zTXt" | b"iTXt" | b"eXIf" | b"tIME");
            if !drop {
                out.extend_from_slice(&raw[pos..chunk_end]);
            }
            pos = chunk_end;
            if ctype == b"IEND" {
                break;
            }
        }
        return out;
    }

    if mime == "image/jpeg" && raw.len() >= 2 && &raw[..2] == b"\xff\xd8" {
        let mut out = Vec::with_capacity(raw.len());
        out.extend_from_slice(b"\xff\xd8");
        let mut pos = 2usize;
        let n = raw.len();
        while pos + 2 <= n {
            if raw[pos] != 0xFF {
                return raw.to_vec();
            }
            let marker = raw[pos + 1];
            if marker == 0xDA {
                out.extend_from_slice(&raw[pos..]);
                break;
            }
            if marker == 0xD9 {
                out.extend_from_slice(&raw[pos..pos + 2]);
                break;
            }
            if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
                out.extend_from_slice(&raw[pos..pos + 2]);
                pos += 2;
                continue;
            }
            if pos + 4 > n {
                return raw.to_vec();
            }
            let seg_len = u16::from_be_bytes([raw[pos + 2], raw[pos + 3]]) as usize;
            let Some(seg_end) = pos.checked_add(2).and_then(|v| v.checked_add(seg_len)) else {
                return raw.to_vec();
            };
            if seg_len < 2 || seg_end > n {
                return raw.to_vec();
            }
            if !((0xE1..=0xEF).contains(&marker) || marker == 0xFE) {
                out.extend_from_slice(&raw[pos..seg_end]);
            }
            pos = seg_end;
        }
        return out;
    }

    raw.to_vec()
}

pub fn store_image_blob(
    raw: &[u8],
    media_root: &Path,
    max_bytes: usize,
) -> Option<MediaManifestEntry> {
    if raw.is_empty() || raw.len() > max_bytes {
        return None;
    }
    let mime = detect_image_mime(raw)?;
    let cleaned = strip_image_metadata(raw, mime);
    let digest = hex::encode(Sha256::digest(&cleaned));
    let ext = mime_to_ext(mime);
    let rel_path = format!("{}/{}.{}", &digest[..2], digest, ext);
    let target = media_root.join(&rel_path);
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).ok()?;
    }
    if !target.is_file() {
        let tmp = target.with_extension(format!("{ext}.tmp"));
        fs::write(&tmp, &cleaned).ok()?;
        fs::rename(&tmp, &target).ok()?;
    }
    Some(MediaManifestEntry {
        sha256: digest,
        media_ref: rel_path,
        media_type: mime.to_string(),
        size_bytes: cleaned.len(),
    })
}

pub fn extract_media_from_messages(
    messages: &[Value],
    media_root: &Path,
    max_bytes: usize,
) -> (Vec<Value>, Vec<MediaManifestEntry>) {
    let mut manifest: Vec<MediaManifestEntry> = Vec::new();
    let mut seen_sha: HashMap<String, usize> = HashMap::new();
    let mut out_msgs: Vec<Value> = Vec::with_capacity(messages.len());

    for m in messages {
        let mut mc = m.clone();
        if let Some(obj) = mc.as_object_mut() {
            if let Some(content) = obj.get("content").and_then(|v| v.as_str()) {
                if content.to_ascii_lowercase().contains("data:image/") {
                    let replaced = DATA_IMAGE_URI_RE.replace_all(content, |caps: &regex::Captures<'_>| {
                        let b64 = caps.get(2).map(|m| m.as_str()).unwrap_or("");
                        let Ok(raw) = B64_STD.decode(b64.as_bytes()) else {
                            return "[DATA_URI_OMITTED]".to_string();
                        };
                        let Some(entry) = store_image_blob(&raw, media_root, max_bytes) else {
                            return "[DATA_URI_OMITTED]".to_string();
                        };
                        let sha_prefix = entry.sha256[..16].to_string();
                        if !seen_sha.contains_key(&entry.sha256) {
                            seen_sha.insert(entry.sha256.clone(), manifest.len());
                            manifest.push(entry);
                        }
                        format!("[MEDIA_REF:{sha_prefix}]")
                    });
                    obj.insert("content".to_string(), Value::String(replaced.into_owned()));
                }
            }
        }
        out_msgs.push(mc);
    }

    (out_msgs, manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png_chunk(ctype: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&(data.len() as u32).to_be_bytes());
        v.extend_from_slice(ctype);
        v.extend_from_slice(data);
        v.extend_from_slice(&[0u8; 4]);
        v
    }

    #[test]
    fn test_strip_png_and_jpeg_metadata() {
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        png.extend_from_slice(&png_chunk(b"IHDR", &[0u8; 13]));
        png.extend_from_slice(&png_chunk(b"tEXt", b"Author\0SecretName"));
        png.extend_from_slice(&png_chunk(b"IEND", b""));
        assert_eq!(detect_image_mime(&png), Some("image/png"));
        let stripped = strip_image_metadata(&png, "image/png");
        assert!(!stripped.windows(10).any(|w| w == b"SecretName"));
        assert!(stripped.windows(4).any(|w| w == b"IHDR"));
        assert!(stripped.windows(4).any(|w| w == b"IEND"));

        // Minimal JPEG with APP1 EXIF + SOS
        let mut jpg = vec![0xFF, 0xD8, 0xFF, 0xE1, 0x00, 0x0C];
        jpg.extend_from_slice(b"ExifSecret");
        jpg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x04, 0x11, 0x22, 0xFF, 0xD9]);
        assert_eq!(detect_image_mime(&jpg), Some("image/jpeg"));
        let stripped_j = strip_image_metadata(&jpg, "image/jpeg");
        assert!(!stripped_j.windows(10).any(|w| w == b"ExifSecret"));
        assert!(stripped_j.starts_with(&[0xFF, 0xD8, 0xFF, 0xDA]));
    }
}
