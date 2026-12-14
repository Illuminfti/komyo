//! Build-time GLSL minifier for slim `core-webgl` builds (zero external dependencies).
//!
//! Keeps readable GLSL sources in `src/render/webgl_shaders.rs` and `src/raw_shader.rs` while
//! stripping comments, redundant whitespace, and dead `extras`-only `#ifdef` branches
//! (`KOMYO_KSL`, `KOMYO_WBOIT`, `KOMYO_FS_STYLIZED`) when `feature = "extras"` is disabled.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::PathBuf;

const CORE_WEBGL_SHADERS: &[&str] = &[
    "VS_CORE_UBER",
    "VS_BLIT_POST",
    "VS_FINISH",
    "FS_FINISH",
    "FS_COLOR",
    "FS_MAIN",
    "FS_SHADOW_OPAQUE",
    "FS_SHADOW_ALPHA",
    "VS_LINE",
    "FS_LINE",
    "VS_SPRITE",
    "FS_SPRITE",
    "VS_POINT",
    "FS_POINT",
];

const RAW_SHADER_PRAGMAS: &[&str] = &[
    "GLSL_PRAGMA_FRAME_VS",
    "GLSL_PRAGMA_FRAME_FS",
    "GLSL_PRAGMA_LIGHTS",
    "GLSL_PRAGMA_CLIP_FS",
    "GLSL_PRAGMA_SKIN_ON",
    "GLSL_PRAGMA_SKIN_OFF",
    "GLSL_PRAGMA_CUSTOM_ATTRS_STATIC",
    "GLSL_PRAGMA_CUSTOM_ATTRS_SKINNED",
    "GLSL_PRAGMA_SHADOW",
    "GLSL_PRAGMA_IBL_SH9",
    "GLSL_PRAGMA_IBL_TEX",
    "GLSL_PRAGMA_SHADOW_OFF",
    "GLSL_PRAGMA_IBL_FALLBACK",
    "GLSL_PRAGMA_MORPH_ON",
    "GLSL_PRAGMA_MORPH_OFF",
];

const DEAD_CORE_DEFS: &[&str] = &[
    "KOMYO_KSL",
    "KOMYO_WBOIT",
    "KOMYO_FS_STYLIZED",
    "KOMYO_FS_AREA_LIGHTS",
    "KOMYO_FS_POINT_SHADOW",
    "KOMYO_POINT_SHADOW",
    "KOMYO_FS_LEGACY_FAST",
    "KOMYO_FS_FAST_PT",
];

const ALWAYS_CORE_DEFS: &[&str] = &["KOMYO_FS_NORMAL_MAP", "KOMYO_FS_PHYS_EXT"];

fn main() {
    println!("cargo:rerun-if-changed=src/render/webgl_shaders.rs");
    println!("cargo:rerun-if-changed=src/raw_shader.rs");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_EXTRAS");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_WEBGL");

    let is_core_webgl = env::var_os("CARGO_FEATURE_WEBGL").is_some()
        && env::var_os("CARGO_FEATURE_EXTRAS").is_none();
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set"));

    if !is_core_webgl {
        fs::write(out_dir.join("core_shaders_min.rs"), "")
            .expect("write empty core_shaders_min.rs");
        fs::write(out_dir.join("core_raw_pragmas_min.rs"), "")
            .expect("write empty core_raw_pragmas_min.rs");
        return;
    }

    let webgl_src = fs::read_to_string("src/render/webgl_shaders.rs")
        .expect("read src/render/webgl_shaders.rs");
    let fs_ubos = extract_const_str(&webgl_src, "GLSL_FS_UBOS")
        .expect("missing shader const GLSL_FS_UBOS in webgl_shaders.rs");
    let display_out = extract_const_str(&webgl_src, "GLSL_DISPLAY_OUT")
        .expect("missing shader const GLSL_DISPLAY_OUT in webgl_shaders.rs");
    let mut shaders_out = String::with_capacity(64 * 1024);
    for &name in CORE_WEBGL_SHADERS {
        let mut body = extract_const_str(&webgl_src, name)
            .unwrap_or_else(|| panic!("missing shader const {name} in webgl_shaders.rs"));
        if body.contains("#pragma komyo_") {
            body = body
                .replace("#pragma komyo_fs_ubos", &fs_ubos)
                .replace("#pragma komyo_display_out", &display_out);
        }
        let min = minify_glsl(&body, DEAD_CORE_DEFS, ALWAYS_CORE_DEFS);
        emit_const(&mut shaders_out, name, &min);
    }
    fs::write(out_dir.join("core_shaders_min.rs"), shaders_out).expect("write core_shaders_min.rs");

    let raw_src = fs::read_to_string("src/raw_shader.rs").expect("read src/raw_shader.rs");
    let mut pragmas_out = String::with_capacity(16 * 1024);
    for &name in RAW_SHADER_PRAGMAS {
        let body = extract_const_str(&raw_src, name)
            .unwrap_or_else(|| panic!("missing pragma const {name} in raw_shader.rs"));
        let min = minify_glsl(&body, &[], &[]);
        emit_const(&mut pragmas_out, name, &min);
    }
    fs::write(out_dir.join("core_raw_pragmas_min.rs"), pragmas_out)
        .expect("write core_raw_pragmas_min.rs");
}

fn emit_const(out: &mut String, name: &str, value: &str) {
    if name == "VS_BLIT_POST" {
        out.push_str("pub(super) ");
    }
    out.push_str("const ");
    out.push_str(name);
    out.push_str(": &str = r\"");
    out.push_str(value);
    out.push_str("\";\n");
}

fn extract_const_str(src: &str, name: &str) -> Option<String> {
    let needle = format!("const {name}: &str = ");
    let start = src.find(&needle)? + needle.len();
    let rest = &src[start..];
    let bytes = rest.as_bytes();
    if bytes.first() == Some(&b'r') {
        let mut hashes = 0usize;
        while bytes.get(1 + hashes) == Some(&b'#') {
            hashes += 1;
        }
        if bytes.get(1 + hashes) != Some(&b'"') {
            return None;
        }
        let body_start = 2 + hashes;
        let mut closing = String::with_capacity(1 + hashes);
        closing.push('"');
        for _ in 0..hashes {
            closing.push('#');
        }
        let body_end = rest[body_start..].find(&closing)?;
        return Some(rest[body_start..body_start + body_end].to_owned());
    }
    if bytes.first() == Some(&b'"') {
        let mut out = String::new();
        let mut i = 1usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'"' {
                return Some(out);
            }
            if b == b'\\' && i + 1 < bytes.len() {
                i += 1;
                match bytes[i] {
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'\\' => out.push('\\'),
                    b'"' => out.push('"'),
                    other => out.push(char::from(other)),
                }
            } else {
                out.push(char::from(b));
            }
            i += 1;
        }
    }
    None
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'.'
}

fn is_punct_byte(b: u8) -> bool {
    matches!(
        b,
        b'{' | b'}'
            | b'('
            | b')'
            | b'['
            | b']'
            | b';'
            | b','
            | b'+'
            | b'-'
            | b'*'
            | b'/'
            | b'='
            | b'<'
            | b'>'
            | b'!'
            | b'&'
            | b'|'
            | b'?'
            | b':'
    )
}

fn compact_glsl_line(line: &str) -> String {
    let bytes = line.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    let mut pending_space = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            pending_space = !out.is_empty();
            i += 1;
            continue;
        }
        if pending_space {
            let prev = *out.last().unwrap_or(&0);
            let keep_space = (is_ident_byte(prev) && is_ident_byte(b))
                || (prev == b'+' && b == b'+')
                || (prev == b'-' && b == b'-')
                || (prev == b'/' && (b == b'/' || b == b'*'))
                || (!is_punct_byte(prev) && !is_punct_byte(b));
            if keep_space {
                out.push(b' ');
            }
            pending_space = false;
        }
        out.push(b);
        i += 1;
    }
    String::from_utf8(out).expect("GLSL is UTF-8")
}

enum BranchMode {
    /// Opening `#if`/`#ifdef`/`#ifndef` was emitted; `#endif` MUST be emitted.
    Emitted { skip_arm: bool },
    /// Opening `#ifdef DEAD` / `#ifndef DEAD` was elided; `#endif` is NOT emitted.
    Elided { active: bool },
    /// Inside an already-skipped ancestor branch; ignore everything until matching `#endif`.
    ParentSkipped,
}

#[allow(clippy::too_many_lines)]
fn minify_glsl(src: &str, strip_defs: &[&str], always_defs: &[&str]) -> String {
    let mut stack: Vec<BranchMode> = Vec::new();
    let mut lines: Vec<String> = Vec::new();

    for raw_line in src.lines() {
        let s = raw_line.trim();
        let rewritten = if s == "#if defined(KOMYO_FS_STYLIZED) || defined(KOMYO_FS_MTOON)"
            && strip_defs.contains(&"KOMYO_FS_STYLIZED")
        {
            "#ifdef KOMYO_FS_MTOON"
        } else if s == "#if !defined(KOMYO_KSL) && !defined(KOMYO_FS_MTOON_ONLY)"
            && strip_defs.contains(&"KOMYO_KSL")
        {
            "#ifndef KOMYO_FS_MTOON_ONLY"
        } else {
            s
        };
        let s = rewritten;
        let is_skipping = stack.last().is_some_and(|m| match *m {
            BranchMode::Emitted { skip_arm } => skip_arm,
            BranchMode::Elided { active } => !active,
            BranchMode::ParentSkipped => true,
        });
        if s.starts_with("#ifdef ") || s.starts_with("#ifndef ") || s.starts_with("#if ") {
            let dead_ifdef = s
                .strip_prefix("#ifdef ")
                .is_some_and(|sym| strip_defs.contains(&sym.trim()))
                || s.strip_prefix("#ifndef ")
                    .is_some_and(|sym| always_defs.contains(&sym.trim()))
                || (s.starts_with("#if ")
                    && strip_defs.iter().any(|d| {
                        let pat = format!("defined({d})");
                        s.contains(&pat) && !s.contains("||") && !s.contains(&format!("!{pat}"))
                    }));
            let always_true_ifndef = s
                .strip_prefix("#ifndef ")
                .is_some_and(|sym| strip_defs.contains(&sym.trim()))
                || s.strip_prefix("#ifdef ")
                    .is_some_and(|sym| always_defs.contains(&sym.trim()));
            if is_skipping {
                stack.push(BranchMode::ParentSkipped);
            } else if dead_ifdef {
                stack.push(BranchMode::Elided { active: false });
            } else if always_true_ifndef {
                stack.push(BranchMode::Elided { active: true });
            } else {
                stack.push(BranchMode::Emitted { skip_arm: false });
                lines.push(s.to_owned());
            }
            continue;
        }
        if s.starts_with("#elif ") {
            let dead_elif = strip_defs
                .iter()
                .any(|d| s == format!("#elif defined({d})"));
            if let Some(top) = stack.last_mut() {
                match top {
                    BranchMode::ParentSkipped => {}
                    BranchMode::Emitted { skip_arm } => {
                        if dead_elif {
                            *skip_arm = true;
                        } else {
                            *skip_arm = false;
                            lines.push(s.to_owned());
                        }
                    }
                    BranchMode::Elided { active } => {
                        if dead_elif || *active {
                            *active = false;
                        } else {
                            let cond = s.strip_prefix("#elif ").unwrap_or("0");
                            *top = BranchMode::Emitted { skip_arm: false };
                            lines.push(format!("#if {cond}"));
                        }
                    }
                }
            }
            continue;
        }
        if s.starts_with("#else") {
            if let Some(top) = stack.last_mut() {
                match top {
                    BranchMode::ParentSkipped => {}
                    BranchMode::Emitted { skip_arm } => {
                        *skip_arm = false;
                        lines.push(s.to_owned());
                    }
                    BranchMode::Elided { active } => {
                        *active = !*active;
                    }
                }
            }
            continue;
        }
        if s.starts_with("#endif") {
            if let Some(BranchMode::Emitted { .. }) = stack.pop() {
                lines.push(s.to_owned());
            }
            continue;
        }
        if is_skipping {
            continue;
        }
        let no_comment = match s.find("//") {
            Some(idx) => s[..idx].trim(),
            None => s,
        };
        if no_comment.is_empty() {
            continue;
        }
        if no_comment.starts_with('#') {
            lines.push(no_comment.to_owned());
        } else {
            let compact = compact_glsl_line(no_comment);
            if !compact.is_empty() {
                lines.push(compact);
            }
        }
    }
    assert!(
        stack.is_empty(),
        "unbalanced GLSL preprocessor stack in minify_glsl"
    );

    let mut opens = 0usize;
    let mut closes = 0usize;
    let mut out = String::with_capacity(src.len() / 2);
    for line in lines {
        if line.starts_with("#if ") || line.starts_with("#ifdef ") || line.starts_with("#ifndef ") {
            opens += 1;
        } else if line.starts_with("#endif") {
            closes += 1;
        }
        if line.starts_with('#') {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&line);
            out.push('\n');
        } else {
            if !out.is_empty() && !out.ends_with('\n') {
                let prev = out.as_bytes()[out.len() - 1];
                let next = line.as_bytes()[0];
                let need_sep = (is_ident_byte(prev) && is_ident_byte(next))
                    || (prev == b'+' && next == b'+')
                    || (prev == b'-' && next == b'-')
                    || (prev == b'/' && (next == b'/' || next == b'*'));
                if need_sep {
                    out.push(' ');
                }
            }
            out.push_str(&line);
        }
    }
    assert_eq!(
        opens, closes,
        "unbalanced #if/#endif after minify_glsl ({opens} vs {closes})"
    );
    out
}
