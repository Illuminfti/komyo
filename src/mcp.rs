//! Compact 4-tool JSON-RPC 2.0 stdio MCP server for `Kōmyō`.
//!
//! Exposes `eval`, `inspect`, `tx`, and `export` in a ~500-token tool schema,
//! backed by [`crate::stage::Stage`], [`crate::cas::CasStore`],
//! [`crate::oracle::evaluate_oracle`], [`crate::pipe::eval_pipe`],
//! [`crate::mesh_ops::check_manifold`], and [`crate::export_glb::export_scene_glb`].

use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, BufWriter, Write};
use std::path::Path;

use image::ImageEncoder;
use serde_json::{Value, json};

use crate::cas::{CasStore, Revision};
use crate::export_glb::export_scene_glb;
use crate::ksl::{KslGraph, KslKind, preset_graph};
use crate::mesh_ops::check_manifold;
use crate::oracle::{OracleConfig, evaluate_oracle};
use crate::pipe::eval_pipe;
use crate::splat::{MAX_SPLATS, SplatCloud};
use crate::stage::{Stage, StageOp};

const PROTOCOL_VERSION: &str = "2024-11-05";
const DEFAULT_INSPECT_VIEWPORT: [u32; 2] = [1280, 720];

#[derive(Debug, Clone)]
struct TxSnapshot {
    base_rev: Option<String>,
    stage: Stage,
}

/// Stateful MCP editing session combining a [`Stage`], [`CasStore`], and transaction state.
#[derive(Debug, Clone, Default)]
pub struct McpSession {
    stage: Stage,
    cas: CasStore,
    snapshots: HashMap<String, Stage>,
    tx: Option<TxSnapshot>,
}

impl McpSession {
    /// Create a fresh empty MCP session.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Borrow the active [`Stage`].
    #[must_use]
    pub const fn stage(&self) -> &Stage {
        &self.stage
    }

    /// Mutably borrow the active [`Stage`].
    pub fn stage_mut(&mut self) -> &mut Stage {
        &mut self.stage
    }

    /// Borrow the content-addressed revision store.
    #[must_use]
    pub const fn cas(&self) -> &CasStore {
        &self.cas
    }

    fn commit_current(&mut self, label: &str) -> Result<Revision, String> {
        let payload = self
            .stage
            .to_json()
            .map_err(|err| err.to_string())?
            .into_bytes();
        let rev = self.cas.commit(payload, label);
        self.snapshots.insert(rev.rev.clone(), self.stage.clone());
        Ok(rev)
    }

    fn restore_revision(&mut self, rev: &str) -> Result<(String, usize, u128), String> {
        let (result, elapsed_us) = measure_elapsed_us(|| {
            let payload = self.cas.revert_payload(rev)?;
            let resolved = self
                .cas
                .head()
                .map_or_else(|| rev.to_owned(), |r| r.rev.clone());
            if let Some(cached) = self.snapshots.get(&resolved) {
                self.stage.clone_from(cached);
            } else {
                let text = std::str::from_utf8(&payload).map_err(|err| {
                    format!("revision '{resolved}' is not valid UTF-8 JSON: {err}")
                })?;
                self.stage = Stage::from_json(text).map_err(|err| err.to_string())?;
            }
            self.tx = None;
            Ok::<(String, usize), String>((resolved, payload.len()))
        });
        let (resolved, bytes) = result?;
        Ok((resolved, bytes, elapsed_us))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn measure_elapsed_us<T>(f: impl FnOnce() -> T) -> (T, u128) {
    let started = std::time::Instant::now();
    let out = f();
    (out, started.elapsed().as_micros())
}

#[cfg(target_arch = "wasm32")]
fn measure_elapsed_us<T>(f: impl FnOnce() -> T) -> (T, u128) {
    (f(), 0)
}

/// Compact 4-tool MCP schema (~480 tokens) returned by `tools/list`.
#[must_use]
pub fn tools_list_value() -> Value {
    json!({
        "tools": [
            {
                "name": "eval",
                "description": "Run Komyo-Pipe script and/or StageOp array, commit CAS revision, optionally run 9-check strict oracle.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "script": { "type": "string", "description": "Komyo-Pipe DSL source." },
                        "ops": { "type": "array", "description": "Atomic StageOp JSON array (spawn, move, rotate_deg, scale, look_at, set_material, set_light, set_environment, add_light, clear_lights, area_light, shadow_cascades, point_shadow, ssr, oit, bloom_mip_levels, set_custom_shader, clear_custom_shader, set_post_shader, set_camera, focus, remove, parent, visible, clip_planes, hdr_studio, shadow_size)." },
                        "strict": { "type": "boolean", "description": "Evaluate 9-invariant oracle after apply." },
                        "label": { "type": "string", "description": "CAS revision label." }
                    }
                }
            },
            {
                "name": "inspect",
                "description": "Inspect stage stats, AABBs, screen projections, SAH-BVH raycast, WT/B/NM topology, CAS history, KSL shader compile, 3DGS splat_info, and/or strict oracle.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "entity": { "type": "string", "description": "Optional entity ID filter/focus." },
                        "strict": { "type": "boolean", "description": "Include 9-invariant oracle report." },
                        "topology": { "type": "boolean", "description": "Include WT/B/NM manifold report." },
                        "history": { "type": "boolean", "description": "Include CAS revision log." },
                        "raycast": {
                            "type": "object",
                            "description": "Optional SAH-BVH raycast query { origin: [x,y,z], dir: [dx,dy,dz] }.",
                            "properties": {
                                "origin": { "type": "array", "items": { "type": "number" } },
                                "dir": { "type": "array", "items": { "type": "number" } }
                            },
                            "required": ["origin", "dir"]
                        },
                        "ksl_compile": {
                            "type": "object",
                            "description": "Validate and compile a KSL shader graph JSON (or { preset: \"plasma\"|\"energy_shield\"|\"lava\"|\"retro_crt\" }) to GLSL 300 es + WGSL."
                        },
                        "splat_info": {
                            "type": "object",
                            "description": "Inspect a 3DGS .splat/.ply file ({ path }) or procedural cloud ({ procedural: { count, seed } })."
                        }
                    }
                }
            },
            {
                "name": "tx",
                "description": "Atomic multi-revision CAS transactions with <1ms revert, rollback, log, and diff.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["begin", "commit", "revert", "rollback", "log", "diff"] },
                        "rev": { "type": "string", "description": "Target or base revision ID." },
                        "other_rev": { "type": "string", "description": "Second revision ID for diff (default: head)." },
                        "label": { "type": "string", "description": "Optional commit label." },
                        "ops": { "type": "array", "description": "Optional atomic StageOp array (parent, visible, clip_planes, hdr_studio, shadow_size, area_light, shadow_cascades, point_shadow, ssr, oit, bloom_mip_levels, set_custom_shader, clear_custom_shader, set_post_shader, etc.) applied before commit." }
                    },
                    "required": ["action"]
                }
            },
            {
                "name": "export",
                "description": "Export stage as JSON, binary GLB, headless PNG / 4-view contact sheet, or zero-GPU path-traced PNG.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "format": { "type": "string", "enum": ["json", "glb", "png", "4view", "contact_sheet", "pathtrace_png"] },
                        "path": { "type": "string", "description": "Destination output file path." },
                        "width": { "type": "integer", "description": "Image or tile width in pixels." },
                        "height": { "type": "integer", "description": "Image or tile height in pixels." },
                        "spp": { "type": "integer", "description": "Samples per pixel for pathtrace_png (1..=512, default 16)." },
                        "strict": { "type": "boolean", "description": "Run 9-invariant oracle (pixel-backed for png/4view/pathtrace_png)." }
                    },
                    "required": ["format", "path"]
                }
            }
        ]
    })
}

fn jsonrpc_ok(id: &Value, result: &Value) -> String {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
    .to_string()
}

fn jsonrpc_err(id: &Value, code: i64, message: impl Into<String>, data: Option<Value>) -> String {
    let mut err = json!({
        "code": code,
        "message": message.into(),
    });
    if let (Some(extra), Some(obj)) = (data, err.as_object_mut()) {
        obj.insert("data".to_owned(), extra);
    }
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": err,
    })
    .to_string()
}

fn tool_result(payload: &Value, is_error: bool) -> Value {
    json!({
        "content": [
            {
                "type": "text",
                "text": payload.to_string(),
            }
        ],
        "isError": is_error,
    })
}

fn tool_error(message: impl Into<String>, hint: impl Into<String>) -> Value {
    tool_result(
        &json!({
            "error": message.into(),
            "hint": hint.into(),
        }),
        true,
    )
}

/// Handle a single newline-delimited JSON-RPC 2.0 MCP request line.
///
/// Returns `None` for blank lines and JSON-RPC notifications (such as
/// `notifications/initialized`) that must not emit a response.
pub fn handle_jsonrpc_line(session: &mut McpSession, line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }

    let req: Value = match serde_json::from_str(trimmed) {
        Ok(val) => val,
        Err(err) => {
            return Some(jsonrpc_err(
                &Value::Null,
                -32700,
                format!("JSON parse error: {err}"),
                None,
            ));
        }
    };

    let id = req.get("id").cloned();
    let Some(method) = req.get("method").and_then(Value::as_str) else {
        let resp_id = id?;
        return Some(jsonrpc_err(
            &resp_id,
            -32600,
            "invalid request: missing string 'method'",
            None,
        ));
    };

    if method == "notifications/initialized"
        || (method.starts_with("notifications/") && id.is_none())
    {
        return None;
    }

    let resp_id = id.unwrap_or(Value::Null);
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    match method {
        "initialize" => {
            let version = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .filter(|v| !v.is_empty())
                .unwrap_or(PROTOCOL_VERSION);
            Some(jsonrpc_ok(
                &resp_id,
                &json!({
                    "protocolVersion": version,
                    "capabilities": {
                        "tools": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "komyo",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            ))
        }
        "ping" => Some(jsonrpc_ok(&resp_id, &json!({}))),
        "tools/list" => Some(jsonrpc_ok(&resp_id, &tools_list_value())),
        "tools/call" => Some(handle_tools_call(session, &resp_id, &params)),
        other => Some(jsonrpc_err(
            &resp_id,
            -32601,
            format!("method not found: '{other}'"),
            None,
        )),
    }
}

fn handle_tools_call(session: &mut McpSession, id: &Value, params: &Value) -> String {
    let Some(name) = params.get("name").and_then(Value::as_str) else {
        return jsonrpc_err(id, -32602, "tools/call requires string 'name'", None);
    };
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    let result = match name {
        "eval" => call_eval(session, &args),
        "inspect" => call_inspect(session, &args),
        "tx" => call_tx(session, &args),
        "export" => call_export(session, &args),
        "ksl_compile" => call_ksl_compile(&args),
        "splat_info" => call_splat_info(&args),
        unknown => {
            return jsonrpc_err(
                id,
                -32602,
                format!("unknown tool '{unknown}'"),
                Some(json!({ "available": ["eval", "inspect", "tx", "export"] })),
            );
        }
    };
    jsonrpc_ok(id, &result)
}

fn call_eval(session: &mut McpSession, args: &Value) -> Value {
    let script = args.get("script").and_then(Value::as_str);
    let ops_val = args.get("ops");
    let strict = args.get("strict").and_then(Value::as_bool).unwrap_or(false);
    let label = args.get("label").and_then(Value::as_str).unwrap_or("eval");

    if script.is_none() && ops_val.is_none() {
        return tool_error(
            "eval requires 'script' and/or 'ops'",
            "pass {\"script\": \"hero = box(1,1,1) | align_y0()\"} or {\"ops\": [...]}",
        );
    }

    let mut staged = session.stage.clone();
    let mut pipe_report = None;

    if let Some(src) = script {
        match eval_pipe(&mut staged, src) {
            Ok(report) => pipe_report = Some(report),
            Err(err) => {
                return tool_result(
                    &json!({
                        "error": err.message,
                        "code": err.code,
                        "path": err.path,
                        "hint": err.hint,
                    }),
                    true,
                );
            }
        }
    }

    if let Some(raw_ops) = ops_val {
        let ops: Vec<StageOp> = match serde_json::from_value(raw_ops.clone()) {
            Ok(parsed) => parsed,
            Err(err) => {
                return tool_error(
                    format!("invalid ops array: {err}"),
                    "provide an array of StageOp objects tagged with \"op\"",
                );
            }
        };
        if let Err(err) = staged.apply_ops(&ops) {
            return tool_result(
                &json!({
                    "error": err.message,
                    "code": err.code,
                    "path": err.path,
                    "hint": err.hint,
                }),
                true,
            );
        }
    }

    session.stage = staged;
    let rev = match session.commit_current(label) {
        Ok(r) => r,
        Err(err) => return tool_error(err, "ensure stage state is serializable"),
    };

    let oracle = strict.then(|| evaluate_oracle(&session.stage, None, &OracleConfig::default()));
    let is_error = oracle.as_ref().is_some_and(|o| !o.pass);

    let mut out = json!({
        "rev": rev.rev,
        "parent": rev.parent,
        "label": rev.label,
        "entities": session.stage.spec().entities.len(),
        "lighting": session.stage.lighting_name(),
    });
    if let Some(map) = out.as_object_mut() {
        if let Some(pipe) = pipe_report {
            map.insert("pipe".to_owned(), json!(pipe));
        }
        if let Some(rep) = oracle {
            map.insert("oracle".to_owned(), json!(rep));
        }
    }
    tool_result(&out, is_error)
}

fn collect_topology_json(stage: &Stage, entity_filter: Option<&str>) -> Value {
    let mut entries = Vec::new();
    for spec in &stage.spec().entities {
        if entity_filter.is_some_and(|id| spec.id != id) {
            continue;
        }
        if let Ok(mesh) = stage.entity_mesh(&spec.id) {
            let t = check_manifold(&mesh);
            let wt = if t.watertight { "OK" } else { "FAIL" };
            let summary = format!("WT={wt} B={} NM={}", t.boundary_edges, t.non_manifold_edges);
            entries.push(json!({
                "id": spec.id,
                "summary": summary,
                "report": t,
            }));
        }
    }
    Value::Array(entries)
}

#[allow(clippy::cast_possible_truncation)]
fn parse_vec3_field(
    obj: &serde_json::Map<String, Value>,
    keys: &[&str],
) -> Result<[f32; 3], String> {
    let raw = keys
        .iter()
        .find_map(|k| obj.get(*k))
        .ok_or_else(|| format!("raycast requires 3-number array '{}'", keys[0]))?;
    let arr = raw
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| format!("raycast '{}' must be a 3-number array [x, y, z]", keys[0]))?;
    let mut out = [0.0_f32; 3];
    for (slot, item) in out.iter_mut().zip(arr) {
        let Some(v) = item.as_f64() else {
            return Err(format!(
                "raycast '{}' elements must be finite numbers",
                keys[0]
            ));
        };
        let f = v as f32;
        if !f.is_finite() {
            return Err(format!(
                "raycast '{}' elements must be finite numbers",
                keys[0]
            ));
        }
        *slot = f;
    }
    Ok(out)
}

fn eval_inspect_raycast(stage: &Stage, ray_val: &Value) -> Result<Value, Value> {
    let Some(obj) = ray_val.as_object() else {
        return Err(tool_error(
            "inspect 'raycast' must be an object with 'origin' and 'dir'",
            "pass {\"raycast\": {\"origin\": [0, 1, 5], \"dir\": [0, 0, -1]}}",
        ));
    };
    let origin = parse_vec3_field(obj, &["origin"])
        .map_err(|msg| tool_error(msg, "pass \"origin\": [x, y, z]"))?;
    let dir = parse_vec3_field(obj, &["dir", "direction"])
        .map_err(|msg| tool_error(msg, "pass \"dir\": [dx, dy, dz]"))?;

    match stage.raycast(origin, dir) {
        Ok(Some(hit)) => Ok(json!({
            "hit": true,
            "entity": hit.entity,
            "instance": hit.instance,
            "geometry": hit.geometry,
            "triangle": hit.triangle,
            "distance": hit.distance,
            "point": hit.point,
            "normal": hit.normal,
            "barycentric": hit.barycentric,
            "front_face": hit.front_face,
        })),
        Ok(None) => Ok(json!({
            "hit": false,
            "entity": Value::Null,
        })),
        Err(err) => Err(tool_result(
            &json!({
                "error": err.message,
                "code": err.code,
                "path": err.path,
                "hint": err.hint,
            }),
            true,
        )),
    }
}

fn eval_ksl_compile_value(raw: &Value) -> Result<Value, Value> {
    let graph = if let Some(s) = raw.as_str() {
        let trimmed = s.trim();
        if trimmed.starts_with('{') {
            KslGraph::from_json(trimmed).map_err(|err| {
                tool_result(
                    &json!({
                        "error": err.message,
                        "code": err.code,
                        "node_id": err.node_id,
                        "hint": err.hint,
                    }),
                    true,
                )
            })?
        } else {
            preset_graph(&trimmed.to_ascii_lowercase()).ok_or_else(|| {
                tool_error(
                    format!("unknown KSL preset '{trimmed}'"),
                    "pass preset \"plasma\", \"energy_shield\", \"lava\", \"retro_crt\", or a KslGraph JSON object",
                )
            })?
        }
    } else if let Some(preset_name) = raw.get("preset").and_then(Value::as_str) {
        preset_graph(&preset_name.trim().to_ascii_lowercase()).ok_or_else(|| {
            tool_error(
                format!("unknown KSL preset '{preset_name}'"),
                "use one of: \"plasma\", \"energy_shield\", \"lava\", \"retro_crt\"",
            )
        })?
    } else {
        let target = raw.get("graph").unwrap_or(raw);
        if let Some(s) = target.as_str() {
            KslGraph::from_json(s).map_err(|err| {
                tool_result(
                    &json!({
                        "error": err.message,
                        "code": err.code,
                        "node_id": err.node_id,
                        "hint": err.hint,
                    }),
                    true,
                )
            })?
        } else {
            serde_json::from_value::<KslGraph>(target.clone()).map_err(|err| {
                tool_error(
                    format!("invalid KSL graph JSON: {err}"),
                    "provide { name, kind, nodes, outputs } or { preset: \"plasma\" }",
                )
            })?
        }
    };

    match graph.kind {
        KslKind::Material => {
            let compiled = graph.compile_material().map_err(|err| {
                tool_result(
                    &json!({
                        "error": err.message,
                        "code": err.code,
                        "node_id": err.node_id,
                        "hint": err.hint,
                    }),
                    true,
                )
            })?;
            Ok(json!({
                "name": graph.name,
                "kind": "material",
                "hash": format!("{:016x}", compiled.hash),
                "node_count": graph.nodes.len(),
                "has_vertex_offset": compiled.has_vertex_offset,
                "glsl_vertex_fn": compiled.glsl_vertex_fn,
                "glsl_fragment_fn": compiled.glsl_fragment_fn,
                "wgsl_vertex_fn": compiled.wgsl_vertex_fn,
                "wgsl_fragment_fn": compiled.wgsl_fragment_fn,
            }))
        }
        KslKind::Post => {
            let compiled = graph.compile_post().map_err(|err| {
                tool_result(
                    &json!({
                        "error": err.message,
                        "code": err.code,
                        "node_id": err.node_id,
                        "hint": err.hint,
                    }),
                    true,
                )
            })?;
            Ok(json!({
                "name": graph.name,
                "kind": "post",
                "hash": format!("{:016x}", compiled.hash),
                "node_count": graph.nodes.len(),
                "glsl_post_fn": compiled.glsl_post_fn,
                "wgsl_post_fn": compiled.wgsl_post_fn,
            }))
        }
    }
}

fn call_ksl_compile(args: &Value) -> Value {
    match eval_ksl_compile_value(args) {
        Ok(payload) => tool_result(&payload, false),
        Err(err_resp) => err_resp,
    }
}

fn eval_splat_info_value(raw: &Value) -> Result<Value, Value> {
    if let Some(proc_val) = raw
        .get("procedural")
        .or_else(|| raw.get("count").is_some().then_some(raw))
    {
        let count_u64 = proc_val
            .get("count")
            .and_then(Value::as_u64)
            .unwrap_or(1000);
        let count = usize::try_from(count_u64).unwrap_or(usize::MAX);
        if count == 0 || count > MAX_SPLATS {
            return Err(tool_error(
                format!("procedural splat count must be in 1..={MAX_SPLATS}, got {count_u64}"),
                "pass a count between 1 and 500000",
            ));
        }
        let seed = proc_val.get("seed").and_then(Value::as_u64).unwrap_or(1);
        let cloud = SplatCloud::generate_procedural(count, seed);
        let info = cloud.info();
        return Ok(json!({
            "format": "procedural",
            "count": info.count,
            "bounds_min": info.bounds_min,
            "bounds_max": info.bounds_max,
            "has_sh1": info.has_sh1,
            "memory_bytes": info.memory_bytes,
        }));
    }

    let path = raw
        .as_str()
        .or_else(|| raw.get("path").and_then(Value::as_str))
        .filter(|p| !p.trim().is_empty())
        .ok_or_else(|| {
            tool_error(
                "splat_info requires 'path' (.splat or .ply file) or 'procedural' ({ count, seed })",
                "pass {\"path\": \"cloud.splat\"} or {\"procedural\": {\"count\": 1024, \"seed\": 42}}",
            )
        })?;

    #[cfg(target_arch = "wasm32")]
    {
        let _ = path;
        Err(tool_error(
            "filesystem splat_info is unavailable on wasm32 targets",
            "pass {\"procedural\": {\"count\": 1024, \"seed\": 42}} or inspect files on native komyo mcp",
        ))
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let bytes = fs::read(path).map_err(|err| {
            tool_error(
                format!("failed to read splat file '{path}': {err}"),
                "verify the .splat or .ply path exists and is readable",
            )
        })?;
        let fmt_hint = raw
            .get("format")
            .and_then(Value::as_str)
            .map(|s| s.trim().trim_start_matches('.').to_ascii_lowercase())
            .or_else(|| {
                Path::new(path)
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase)
            });
        let is_ply = match fmt_hint.as_deref() {
            Some("ply") => true,
            Some("splat") => false,
            _ => bytes.starts_with(b"ply\n") || bytes.starts_with(b"ply\r\n"),
        };
        let (cloud, fmt_label) = if is_ply {
            (
                SplatCloud::from_ply_bytes(&bytes).map_err(|err| {
                    tool_error(
                        format!("failed to parse 3DGS PLY '{path}': {err}"),
                        "provide a valid binary_little_endian Inria 3DGS .ply file",
                    )
                })?,
                "ply",
            )
        } else {
            (
                SplatCloud::from_splat_bytes(&bytes).map_err(|err| {
                    tool_error(
                        format!("failed to parse .splat '{path}': {err}"),
                        "provide a valid 32-byte-per-splat Antimatter15 .splat file",
                    )
                })?,
                "splat",
            )
        };
        let info = cloud.info();
        Ok(json!({
            "path": path,
            "format": fmt_label,
            "count": info.count,
            "bounds_min": info.bounds_min,
            "bounds_max": info.bounds_max,
            "has_sh1": info.has_sh1,
            "memory_bytes": info.memory_bytes,
        }))
    }
}

fn call_splat_info(args: &Value) -> Value {
    match eval_splat_info_value(args) {
        Ok(payload) => tool_result(&payload, false),
        Err(err_resp) => err_resp,
    }
}

fn call_inspect(session: &McpSession, args: &Value) -> Value {
    let entity_filter = args.get("entity").and_then(Value::as_str);
    let raycast_json = if let Some(ray_val) = args.get("raycast") {
        match eval_inspect_raycast(&session.stage, ray_val) {
            Ok(val) => Some(val),
            Err(err_resp) => return err_resp,
        }
    } else {
        None
    };
    let ksl_json = if let Some(ksl_val) = args.get("ksl_compile") {
        match eval_ksl_compile_value(ksl_val) {
            Ok(val) => Some(val),
            Err(err_resp) => return err_resp,
        }
    } else {
        None
    };
    let splat_json = if let Some(splat_val) = args.get("splat_info") {
        match eval_splat_info_value(splat_val) {
            Ok(val) => Some(val),
            Err(err_resp) => return err_resp,
        }
    } else {
        None
    };

    let report = match session.stage.inspect(DEFAULT_INSPECT_VIEWPORT) {
        Ok(r) => r,
        Err(err) => {
            return tool_result(
                &json!({
                    "error": err.message,
                    "code": err.code,
                    "path": err.path,
                    "hint": err.hint,
                }),
                true,
            );
        }
    };

    if let Some(id) = entity_filter
        && !session.stage.has_entity(id)
    {
        return tool_error(
            format!("entity '{id}' not found in stage"),
            format!("available entity IDs: {:?}", session.stage.entity_ids()),
        );
    }

    let entities_json: Vec<Value> = report
        .entities
        .iter()
        .filter(|e| entity_filter.is_none_or(|id| e.id == id))
        .map(|e| json!(e))
        .collect();

    let mut out = json!({
        "head_rev": session.cas.head().map(|r| r.rev.as_str()),
        "viewport": report.viewport,
        "entity_count": report.entity_count,
        "triangles": report.triangles,
        "materials": report.materials,
        "bounds_min": report.bounds_min,
        "bounds_max": report.bounds_max,
        "camera_eye": report.camera_eye,
        "light_preset": report.light_preset,
        "entities": entities_json,
        "diagnostics": report.diagnostics,
    });

    if let Some(map) = out.as_object_mut() {
        attach_inspect_extras(
            map,
            session,
            entity_filter,
            raycast_json,
            ksl_json,
            splat_json,
            args,
        );
    }

    tool_result(&out, false)
}

fn attach_inspect_extras(
    map: &mut serde_json::Map<String, Value>,
    session: &McpSession,
    entity_filter: Option<&str>,
    raycast_json: Option<Value>,
    ksl_json: Option<Value>,
    splat_json: Option<Value>,
    args: &Value,
) {
    let strict = args.get("strict").and_then(Value::as_bool).unwrap_or(false);
    let topology = args
        .get("topology")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let history = args
        .get("history")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if !session.stage.environment().is_legacy_default() {
        map.insert("environment".to_owned(), json!(session.stage.environment()));
    }
    if !session.stage.custom_shaders().is_empty() {
        let slots: Vec<u32> = session.stage.custom_shaders().keys().copied().collect();
        map.insert("custom_shaders".to_owned(), json!(slots));
    }
    if let Some(post) = session.stage.post_shader() {
        map.insert("post_shader".to_owned(), json!(post.name));
    }
    if let Some(ray_out) = raycast_json {
        map.insert("raycast".to_owned(), ray_out);
    }
    if let Some(ksl_out) = ksl_json {
        map.insert("ksl_compile".to_owned(), ksl_out);
    }
    if let Some(splat_out) = splat_json {
        map.insert("splat_info".to_owned(), splat_out);
    }
    if topology {
        map.insert(
            "topology".to_owned(),
            collect_topology_json(&session.stage, entity_filter),
        );
    }
    if history {
        map.insert(
            "history".to_owned(),
            json!({
                "active_tx": session.tx.is_some(),
                "head": session.cas.head(),
                "revisions": session.cas.log(),
            }),
        );
    }
    if strict {
        let cfg = OracleConfig {
            focus_entity: entity_filter.map(str::to_owned),
            ..OracleConfig::default()
        };
        let oracle = evaluate_oracle(&session.stage, None, &cfg);
        map.insert("oracle".to_owned(), json!(oracle));
    }
}

fn call_tx(session: &mut McpSession, args: &Value) -> Value {
    let Some(action) = args.get("action").and_then(Value::as_str) else {
        return tool_error(
            "tx requires string 'action'",
            "use one of: begin, commit, revert, rollback, log, diff",
        );
    };

    match action {
        "begin" => tx_begin(session, args),
        "commit" => tx_commit(session, args),
        "revert" => tx_revert(session, args),
        "rollback" => tx_rollback(session),
        "log" => tool_result(
            &json!({
                "action": "log",
                "active_tx": session.tx.is_some(),
                "head": session.cas.head(),
                "revisions": session.cas.log(),
            }),
            false,
        ),
        "diff" => tx_diff(session, args),
        other => tool_error(
            format!("unknown tx action '{other}'"),
            "use one of: begin, commit, revert, rollback, log, diff",
        ),
    }
}

fn tx_begin(session: &mut McpSession, args: &Value) -> Value {
    if session.tx.is_some() {
        return tool_error(
            "a transaction is already active",
            "call tx with action 'commit' or 'rollback' before beginning another",
        );
    }
    let label = args
        .get("label")
        .and_then(Value::as_str)
        .unwrap_or("tx:begin");
    let base_rev = if let Some(head) = session.cas.head() {
        Some(head.rev.clone())
    } else {
        match session.commit_current(label) {
            Ok(rev) => Some(rev.rev),
            Err(err) => return tool_error(err, "ensure stage state is serializable"),
        }
    };
    session.tx = Some(TxSnapshot {
        base_rev: base_rev.clone(),
        stage: session.stage.clone(),
    });
    tool_result(
        &json!({
            "action": "begin",
            "active_tx": true,
            "base_rev": base_rev,
        }),
        false,
    )
}

fn tx_commit(session: &mut McpSession, args: &Value) -> Value {
    let label = args
        .get("label")
        .and_then(Value::as_str)
        .unwrap_or("tx:commit");
    if let Some(raw_ops) = args.get("ops") {
        let ops: Vec<StageOp> = match serde_json::from_value(raw_ops.clone()) {
            Ok(parsed) => parsed,
            Err(err) => {
                return tool_error(
                    format!("invalid ops array: {err}"),
                    "provide an array of StageOp objects tagged with \"op\"",
                );
            }
        };
        let mut staged = session.stage.clone();
        if let Err(err) = staged.apply_ops(&ops) {
            return tool_result(
                &json!({
                    "error": err.message,
                    "code": err.code,
                    "path": err.path,
                    "hint": err.hint,
                }),
                true,
            );
        }
        session.stage = staged;
    }
    match session.commit_current(label) {
        Ok(rev) => {
            session.tx = None;
            tool_result(
                &json!({
                    "action": "commit",
                    "active_tx": false,
                    "revision": rev,
                }),
                false,
            )
        }
        Err(err) => tool_error(err, "ensure stage state is valid before committing"),
    }
}

fn tx_revert(session: &mut McpSession, args: &Value) -> Value {
    let Some(rev) = args.get("rev").and_then(Value::as_str) else {
        return tool_error(
            "tx revert requires 'rev'",
            "pass a revision ID from tx log, e.g. {\"action\":\"revert\",\"rev\":\"...\"}",
        );
    };
    match session.restore_revision(rev) {
        Ok((resolved, bytes, elapsed_us)) => tool_result(
            &json!({
                "action": "revert",
                "rev": resolved,
                "bytes": bytes,
                "entities": session.stage.spec().entities.len(),
                "elapsed_us": elapsed_us,
            }),
            false,
        ),
        Err(err) => tool_error(
            err,
            "run tx with action 'log' to inspect available revisions",
        ),
    }
}

fn tx_rollback(session: &mut McpSession) -> Value {
    if let Some(snap) = session.tx.take() {
        session.stage = snap.stage;
        if let Some(base) = &snap.base_rev {
            let _ = session.cas.revert_payload(base);
        }
        return tool_result(
            &json!({
                "action": "rollback",
                "active_tx": false,
                "restored_rev": snap.base_rev,
                "entities": session.stage.spec().entities.len(),
            }),
            false,
        );
    }

    let parent = session.cas.head().and_then(|h| h.parent.clone());
    if let Some(prev_rev) = parent {
        return match session.restore_revision(&prev_rev) {
            Ok((resolved, bytes, elapsed_us)) => tool_result(
                &json!({
                    "action": "rollback",
                    "active_tx": false,
                    "restored_rev": resolved,
                    "bytes": bytes,
                    "entities": session.stage.spec().entities.len(),
                    "elapsed_us": elapsed_us,
                }),
                false,
            ),
            Err(err) => tool_error(err, "run tx log to pick a revision to revert to"),
        };
    }

    tool_error(
        "nothing to rollback (no active transaction and no parent revision)",
        "start a transaction with tx begin or pass an explicit rev to tx revert",
    )
}

fn tx_diff(session: &McpSession, args: &Value) -> Value {
    let head = session.cas.head();
    let rev_a = args
        .get("rev")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| head.and_then(|h| h.parent.clone()));
    let rev_b = args
        .get("other_rev")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| head.map(|h| h.rev.clone()));

    let (Some(a), Some(b)) = (rev_a, rev_b) else {
        return tool_error(
            "tx diff requires two revisions (or at least 2 commits in history)",
            "pass {\"action\":\"diff\",\"rev\":\"<a_rev>\",\"other_rev\":\"<b_rev>\"}",
        );
    };

    match session.cas.diff_summary(&a, &b) {
        Ok(diff) => tool_result(
            &json!({
                "action": "diff",
                "diff": diff,
            }),
            false,
        ),
        Err(err) => tool_error(err, "run tx log to inspect valid revision IDs"),
    }
}

fn write_output_file(path: &str, bytes: &[u8]) -> Result<(), String> {
    let out_path = Path::new(path);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|err| format!("failed to create directory '{}': {err}", parent.display()))?;
    }
    fs::write(out_path, bytes).map_err(|err| format!("failed to write '{path}': {err}"))
}

fn call_export(session: &McpSession, args: &Value) -> Value {
    let Some(format) = args.get("format").and_then(Value::as_str) else {
        return tool_error(
            "export requires string 'format'",
            "use one of: json, glb, png, 4view, contact_sheet, pathtrace_png",
        );
    };
    let Some(path) = args
        .get("path")
        .and_then(Value::as_str)
        .filter(|p| !p.trim().is_empty())
    else {
        return tool_error(
            "export requires non-empty string 'path'",
            "provide an output file path such as \"out.glb\" or \"out.png\"",
        );
    };
    let strict = args.get("strict").and_then(Value::as_bool).unwrap_or(false);

    match format {
        "json" => export_json(session, path, strict),
        "glb" => export_glb(session, path, strict),
        "png" => export_png(session, args, path, strict),
        "4view" | "contact_sheet" => export_4view(session, args, path, strict),
        "pathtrace_png" => export_pathtrace_png(session, args, path, strict),
        other => tool_error(
            format!("unsupported export format '{other}'"),
            "use one of: json, glb, png, 4view, contact_sheet, pathtrace_png",
        ),
    }
}

fn export_json(session: &McpSession, path: &str, strict: bool) -> Value {
    let json_text = match session.stage.to_json() {
        Ok(s) => s,
        Err(err) => return tool_error(err.message, err.hint),
    };
    if let Err(err) = write_output_file(path, json_text.as_bytes()) {
        return tool_error(err, "verify the output path is writable");
    }
    let oracle = strict.then(|| evaluate_oracle(&session.stage, None, &OracleConfig::default()));
    let is_error = oracle.as_ref().is_some_and(|o| !o.pass);
    let mut out = json!({
        "format": "json",
        "path": path,
        "bytes": json_text.len(),
    });
    if let (Some(rep), Some(map)) = (oracle, out.as_object_mut()) {
        map.insert("oracle".to_owned(), json!(rep));
    }
    tool_result(&out, is_error)
}

fn export_glb(session: &McpSession, path: &str, strict: bool) -> Value {
    let scene = match session.stage.to_scene() {
        Ok(s) => s,
        Err(err) => return tool_error(err.message, err.hint),
    };
    let bytes = match export_scene_glb(&scene) {
        Ok(b) => b,
        Err(err) => return tool_error(err, "ensure stage has valid geometries and materials"),
    };
    if let Err(err) = write_output_file(path, &bytes) {
        return tool_error(err, "verify the output path is writable");
    }
    let oracle = strict.then(|| evaluate_oracle(&session.stage, None, &OracleConfig::default()));
    let is_error = oracle.as_ref().is_some_and(|o| !o.pass);
    let mut out = json!({
        "format": "glb",
        "path": path,
        "bytes": bytes.len(),
        "instances": scene.instances.len(),
        "geometries": scene.geometries.len(),
    });
    if let (Some(rep), Some(map)) = (oracle, out.as_object_mut()) {
        map.insert("oracle".to_owned(), json!(rep));
    }
    tool_result(&out, is_error)
}

fn parse_u32_range(
    args: &Value,
    key: &str,
    default_val: u32,
    min: u32,
    max: u32,
) -> Result<u32, String> {
    let Some(raw) = args.get(key) else {
        return Ok(default_val);
    };
    let Some(v) = raw.as_u64() else {
        return Err(format!("'{key}' must be a positive integer"));
    };
    let dim = u32::try_from(v).map_err(|_| format!("'{key}' out of u32 range"))?;
    if !(min..=max).contains(&dim) {
        return Err(format!("'{key}' must be in {min}..={max}, got {dim}"));
    }
    Ok(dim)
}

fn parse_dim(args: &Value, key: &str, default_val: u32) -> Result<u32, String> {
    parse_u32_range(args, key, default_val, 1, 4096)
}

fn encode_png_rgba(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    image::codecs::png::PngEncoder::new(&mut out)
        .write_image(rgba, width, height, image::ExtendedColorType::Rgba8)
        .map_err(|e| format!("PNG encode failed: {e}"))?;
    Ok(out)
}

fn export_pathtrace_png(session: &McpSession, args: &Value, path: &str, strict: bool) -> Value {
    let width = match parse_u32_range(
        args,
        "width",
        256,
        crate::pathtrace::MIN_DIM,
        crate::pathtrace::MAX_DIM,
    ) {
        Ok(w) => w,
        Err(err) => return tool_error(err, "pass width in 16..=2048"),
    };
    let height = match parse_u32_range(
        args,
        "height",
        192,
        crate::pathtrace::MIN_DIM,
        crate::pathtrace::MAX_DIM,
    ) {
        Ok(h) => h,
        Err(err) => return tool_error(err, "pass height in 16..=2048"),
    };
    let spp = match parse_u32_range(
        args,
        "spp",
        16,
        crate::pathtrace::MIN_SPP,
        crate::pathtrace::MAX_SPP,
    ) {
        Ok(s) => s,
        Err(err) => return tool_error(err, "pass spp in 1..=512"),
    };

    let pt = match session.stage.render_pathtraced(width, height, spp) {
        Ok(res) => res,
        Err(err) => return tool_error(err.message, err.hint),
    };
    let png = match encode_png_rgba(&pt.rgba, pt.width, pt.height) {
        Ok(bytes) => bytes,
        Err(err) => return tool_error(err, "failed to encode pathtrace PNG buffer"),
    };
    if let Err(err) = write_output_file(path, &png) {
        return tool_error(err, "verify the output path is writable");
    }

    let oracle = strict.then(|| {
        evaluate_oracle(
            &session.stage,
            Some((&pt.rgba, pt.width, pt.height)),
            &OracleConfig::default(),
        )
    });
    let is_error = oracle.as_ref().is_some_and(|o| !o.pass);
    let mut out = json!({
        "format": "pathtrace_png",
        "path": path,
        "width": pt.width,
        "height": pt.height,
        "spp": pt.samples,
        "rays_traced": pt.rays_traced,
        "bytes": png.len(),
    });
    if let (Some(rep), Some(map)) = (oracle, out.as_object_mut()) {
        map.insert("oracle".to_owned(), json!(rep));
    }
    tool_result(&out, is_error)
}

#[cfg(not(target_arch = "wasm32"))]
fn export_png(session: &McpSession, args: &Value, path: &str, strict: bool) -> Value {
    let width = match parse_dim(args, "width", 1280) {
        Ok(w) => w,
        Err(err) => return tool_error(err, "pass width in 1..=4096"),
    };
    let height = match parse_dim(args, "height", 720) {
        Ok(h) => h,
        Err(err) => return tool_error(err, "pass height in 1..=4096"),
    };

    let rgba = match native_render::render_stage_rgba(&session.stage, width, height) {
        Ok(pixels) => pixels,
        Err(err) => {
            return tool_error(
                err,
                "ensure a headless Vulkan/Metal/DX12/GLES GPU or software adapter is available",
            );
        }
    };
    let png = match encode_png_rgba(&rgba, width, height) {
        Ok(bytes) => bytes,
        Err(err) => return tool_error(err, "failed to encode PNG buffer"),
    };
    if let Err(err) = write_output_file(path, &png) {
        return tool_error(err, "verify the output path is writable");
    }

    let oracle = strict.then(|| {
        evaluate_oracle(
            &session.stage,
            Some((&rgba, width, height)),
            &OracleConfig::default(),
        )
    });
    let is_error = oracle.as_ref().is_some_and(|o| !o.pass);
    let mut out = json!({
        "format": "png",
        "path": path,
        "width": width,
        "height": height,
        "bytes": png.len(),
    });
    if let (Some(rep), Some(map)) = (oracle, out.as_object_mut()) {
        map.insert("oracle".to_owned(), json!(rep));
    }
    tool_result(&out, is_error)
}

#[cfg(not(target_arch = "wasm32"))]
fn export_4view(session: &McpSession, args: &Value, path: &str, strict: bool) -> Value {
    let tile_w = match parse_dim(args, "width", 640) {
        Ok(w) => w,
        Err(err) => return tool_error(err, "pass tile width in 1..=4096"),
    };
    let tile_h = match parse_dim(args, "height", 480) {
        Ok(h) => h,
        Err(err) => return tool_error(err, "pass tile height in 1..=4096"),
    };

    let (hero_rgba, sheet_rgba, sheet_w, sheet_h) =
        match native_render::render_stage_4view(&session.stage, tile_w, tile_h) {
            Ok(data) => data,
            Err(err) => {
                return tool_error(
                    err,
                    "ensure a headless GPU or software adapter is available",
                );
            }
        };
    let png = match encode_png_rgba(&sheet_rgba, sheet_w, sheet_h) {
        Ok(bytes) => bytes,
        Err(err) => return tool_error(err, "failed to encode 4-view PNG buffer"),
    };
    if let Err(err) = write_output_file(path, &png) {
        return tool_error(err, "verify the output path is writable");
    }

    let oracle = strict.then(|| {
        evaluate_oracle(
            &session.stage,
            Some((&hero_rgba, tile_w, tile_h)),
            &OracleConfig::default(),
        )
    });
    let is_error = oracle.as_ref().is_some_and(|o| !o.pass);
    let mut out = json!({
        "format": "4view",
        "path": path,
        "width": sheet_w,
        "height": sheet_h,
        "tile_width": tile_w,
        "tile_height": tile_h,
        "bytes": png.len(),
    });
    if let (Some(rep), Some(map)) = (oracle, out.as_object_mut()) {
        map.insert("oracle".to_owned(), json!(rep));
    }
    tool_result(&out, is_error)
}

#[cfg(target_arch = "wasm32")]
fn export_png(_session: &McpSession, args: &Value, path: &str, _strict: bool) -> Value {
    let _ = (parse_dim(args, "width", 1280), path);
    tool_error(
        "headless PNG export is unavailable on wasm32 targets",
        "run komyo mcp on a native target for headless PNG rendering, or use format 'glb'/'json' on wasm32",
    )
}

#[cfg(target_arch = "wasm32")]
fn export_4view(_session: &McpSession, args: &Value, path: &str, _strict: bool) -> Value {
    let _ = (parse_dim(args, "width", 640), path);
    tool_error(
        "headless 4-view contact sheet export is unavailable on wasm32 targets",
        "run komyo mcp on a native target for headless 4-view rendering, or render via browser Viewer",
    )
}

#[cfg(not(target_arch = "wasm32"))]
mod native_render {
    use std::f32::consts::FRAC_PI_2;

    use crate::oracle::compose_4view_contact_sheet;
    use crate::render::{Camera, Renderer, View, request_device};
    use crate::stage::Stage;

    struct OffscreenRig {
        renderer: Renderer,
        out_tex: wgpu::Texture,
        readback: wgpu::Buffer,
        width: u32,
        height: u32,
        stride: u32,
    }

    impl OffscreenRig {
        fn new(stage: &Stage, width: u32, height: u32) -> Result<Self, String> {
            let scene = stage.to_scene().map_err(|e| e.to_string())?;
            let instance = wgpu::Instance::new(
                wgpu::InstanceDescriptor::new_without_display_handle_from_env(),
            );
            let adapter = pollster::block_on(
                instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
            )
            .map_err(|e| format!("no headless GPU adapter available: {e}"))?;
            let (device, queue) = pollster::block_on(request_device(&adapter))
                .map_err(|e| format!("failed to create wgpu device: {e}"))?;
            let format = wgpu::TextureFormat::Rgba8UnormSrgb;
            let renderer = Renderer::new(device, queue, format, [width, height], scene)
                .map_err(|e| format!("failed to initialize renderer: {e}"))?;

            let size = wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            };
            let out_tex = renderer.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("mcp_offscreen"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let stride = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            let readback = renderer.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("mcp_readback"),
                size: u64::from(stride) * u64::from(height),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            Ok(Self {
                renderer,
                out_tex,
                readback,
                width,
                height,
                stride,
            })
        }

        fn capture(&mut self, camera: Camera, view: Option<View>) -> Result<Vec<u8>, String> {
            let out_view = self
                .out_tex
                .create_view(&wgpu::TextureViewDescriptor::default());
            self.renderer.render_from(&out_view, camera, 0.0, view);

            let mut encoder = self
                .renderer
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            encoder.copy_texture_to_buffer(
                self.out_tex.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(self.stride),
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d {
                    width: self.width,
                    height: self.height,
                    depth_or_array_layers: 1,
                },
            );
            self.renderer.queue().submit([encoder.finish()]);

            let (tx, rx) = std::sync::mpsc::channel();
            self.readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
            self.renderer
                .device()
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| format!("GPU poll error: {e}"))?;
            rx.recv()
                .map_err(|e| format!("readback channel error: {e}"))?
                .map_err(|e| format!("buffer map error: {e}"))?;

            let mut packed = Vec::with_capacity((self.width as usize) * (self.height as usize) * 4);
            {
                let mapped = self
                    .readback
                    .slice(..)
                    .get_mapped_range()
                    .map_err(|e| format!("mapped range error: {e}"))?;
                let row_bytes = (self.width as usize) * 4;
                for row in mapped.chunks_exact(self.stride as usize) {
                    packed.extend_from_slice(&row[..row_bytes]);
                }
            }
            self.readback.unmap();
            Ok(packed)
        }
    }

    #[allow(clippy::cast_precision_loss)]
    pub(super) fn render_stage_rgba(
        stage: &Stage,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        let aspect = width as f32 / height as f32;
        let (vp, eye) = stage.view_projection(aspect).map_err(|e| e.to_string())?;
        let view = View::new(vp, eye).map_err(|e| e.to_string())?;
        let mut rig = OffscreenRig::new(stage, width, height)?;
        let camera = Camera {
            light: stage.spec().light.as_u32(),
            ..Camera::default()
        };
        rig.capture(camera, Some(view))
    }

    pub(super) fn render_stage_4view(
        stage: &Stage,
        tile_w: u32,
        tile_h: u32,
    ) -> Result<(Vec<u8>, Vec<u8>, u32, u32), String> {
        let mut rig = OffscreenRig::new(stage, tile_w, tile_h)?;
        let light = stage.spec().light.as_u32();
        let angles = [
            (0.0_f32, 0.0_f32),
            (FRAC_PI_2, 0.0_f32),
            (0.0_f32, 1.52_f32),
            (32.0_f32.to_radians(), 20.0_f32.to_radians()),
        ];

        let mut frames = Vec::with_capacity(4);
        for (yaw, pitch) in angles {
            let cam = Camera {
                yaw,
                pitch,
                distance: 1.0,
                light,
                wireframe: false,
            };
            frames.push(rig.capture(cam, None)?);
        }

        let (sheet, sheet_w, sheet_h) = compose_4view_contact_sheet(
            [&frames[0], &frames[1], &frames[2], &frames[3]],
            tile_w,
            tile_h,
            ["FRONT", "RIGHT", "TOP", "3/4 HERO"],
        );
        let hero = frames.pop().unwrap_or_default();
        Ok((hero, sheet, sheet_w, sheet_h))
    }
}

/// Run the JSON-RPC 2.0 MCP server over `stdin`/`stdout`, flushing after each response
/// and exiting cleanly on `EOF`.
///
/// # Errors
/// Returns an error if reading `stdin` or writing/flushing `stdout` fails.
pub fn run_stdio_mcp() -> anyhow::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    let mut session = McpSession::new();

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        if let Some(response) = handle_jsonrpc_line(&mut session, &line) {
            writeln!(writer, "{response}")?;
            writer.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call_rpc(session: &mut McpSession, line: &str) -> Value {
        let text = handle_jsonrpc_line(session, line).expect("expected JSON-RPC response");
        serde_json::from_str(&text).expect("valid JSON-RPC response")
    }

    fn call_tool(
        session: &mut McpSession,
        id: i64,
        name: &str,
        arguments: &Value,
    ) -> (Value, Value) {
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": { "name": name, "arguments": arguments }
        })
        .to_string();
        let resp = call_rpc(session, &req);
        let text = resp["result"]["content"][0]["text"]
            .as_str()
            .expect("tool content text");
        let payload: Value = serde_json::from_str(text).expect("tool JSON payload");
        (resp, payload)
    }

    #[test]
    fn mcp_handshake_and_tools_list_expose_four_compact_tools() {
        let mut session = McpSession::new();

        let init = call_rpc(
            &mut session,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#,
        );
        assert_eq!(init["id"], json!(1));
        assert_eq!(init["result"]["serverInfo"]["name"], json!("komyo"));

        // notifications/initialized must emit no response.
        assert!(
            handle_jsonrpc_line(
                &mut session,
                r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            )
            .is_none()
        );

        let ping = call_rpc(&mut session, r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#);
        assert_eq!(ping["result"], json!({}));

        let list = call_rpc(
            &mut session,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/list"}"#,
        );
        let tools = list["result"]["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 4);
        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        assert_eq!(names, vec!["eval", "inspect", "tx", "export"]);
    }

    #[test]
    fn mcp_full_roundtrip_eval_inspect_tx_revert_and_export_glb() {
        let mut session = McpSession::new();

        // 1. eval via ops + strict oracle
        let hero_op = json!({
            "op": "spawn", "id": "hero",
            "shape": { "type": "box", "size": [1.0, 2.0, 1.0] },
            "at": [0.0, 1.0, 0.0], "material": "gold"
        });
        let (r1, eval1) = call_tool(
            &mut session,
            1,
            "eval",
            &json!({ "ops": [hero_op], "strict": true, "label": "initial hero" }),
        );
        assert_eq!(r1["result"]["isError"], json!(false));
        let rev1 = eval1["rev"].as_str().expect("rev1").to_owned();
        assert_eq!(rev1.len(), 16);
        assert_eq!(eval1["oracle"]["pass"], json!(true));
        assert_eq!(eval1["oracle"]["total"], json!(9));

        // 2. eval via Komyo-Pipe DSL adding a second entity
        let (r2, eval2) = call_tool(
            &mut session,
            2,
            "eval",
            &json!({
                "script": "orb = sphere(0.4) | mat(\"chrome\") | align_y0() | place(1.8, 0, 0)",
                "label": "add orb via pipe"
            }),
        );
        assert_eq!(r2["result"]["isError"], json!(false));
        let rev2 = eval2["rev"].as_str().expect("rev2").to_owned();
        assert_ne!(rev1, rev2);
        assert_eq!(eval2["entities"], json!(2));

        // 3. inspect with topology, history, and strict oracle
        let (ri, insp) = call_tool(
            &mut session,
            3,
            "inspect",
            &json!({ "strict": true, "topology": true, "history": true }),
        );
        assert_eq!(ri["result"]["isError"], json!(false));
        assert_eq!(insp["entity_count"], json!(2));
        assert_eq!(insp["oracle"]["pass"], json!(true));
        assert_eq!(insp["topology"].as_array().expect("topology").len(), 2);
        assert_eq!(
            insp["history"]["revisions"].as_array().expect("revs").len(),
            2
        );

        // 4. tx diff + instant revert back to rev1
        let (_, diff) = call_tool(
            &mut session,
            4,
            "tx",
            &json!({ "action": "diff", "rev": rev1, "other_rev": rev2 }),
        );
        assert_eq!(diff["diff"]["entities"]["added"], json!(["orb"]));

        let (rr, rev_out) = call_tool(
            &mut session,
            5,
            "tx",
            &json!({ "action": "revert", "rev": rev1 }),
        );
        assert_eq!(rr["result"]["isError"], json!(false));
        assert_eq!(rev_out["rev"], json!(rev1));
        assert_eq!(rev_out["entities"], json!(1));
        assert!(session.stage().has_entity("hero") && !session.stage().has_entity("orb"));

        // 5. export glb and round-trip via crate::from_glb
        let tmp_glb =
            std::env::temp_dir().join(format!("komyo_mcp_roundtrip_{}.glb", std::process::id()));
        let (re, exp) = call_tool(
            &mut session,
            6,
            "export",
            &json!({ "format": "glb", "path": tmp_glb.to_string_lossy(), "strict": true }),
        );
        assert_eq!(re["result"]["isError"], json!(false));
        assert_eq!(exp["format"], json!("glb"));
        assert_eq!(exp["instances"], json!(1));
        assert_eq!(exp["oracle"]["pass"], json!(true));

        let glb_bytes = fs::read(&tmp_glb).expect("read exported glb");
        let _ = fs::remove_file(&tmp_glb);
        assert!(glb_bytes.starts_with(b"glTF"));
        assert_eq!(crate::from_glb(&glb_bytes).expect("glb").instances.len(), 1);
    }

    #[test]
    fn tx_begin_and_rollback_restore_stage_atomically() {
        let mut session = McpSession::new();
        let _ = call_tool(
            &mut session,
            1,
            "eval",
            &json!({
                "ops": [{
                    "op": "spawn",
                    "id": "base",
                    "shape": { "type": "box", "size": [2.0, 0.5, 2.0] },
                    "at": [0.0, 0.25, 0.0],
                    "material": "clay"
                }]
            }),
        );

        let (rb_begin, _) = call_tool(&mut session, 2, "tx", &json!({ "action": "begin" }));
        assert_eq!(rb_begin["result"]["isError"], json!(false));

        let _ = call_tool(
            &mut session,
            3,
            "eval",
            &json!({
                "ops": [{
                    "op": "spawn",
                    "id": "temp",
                    "shape": { "type": "sphere", "radius": 0.5 },
                    "at": [0.0, 1.0, 0.0],
                    "material": "gold"
                }]
            }),
        );
        assert!(session.stage().has_entity("temp"));

        let (rb, _) = call_tool(&mut session, 4, "tx", &json!({ "action": "rollback" }));
        assert_eq!(rb["result"]["isError"], json!(false));
        assert!(session.stage().has_entity("base"));
        assert!(!session.stage().has_entity("temp"));
    }

    #[test]
    fn mcp_inspect_raycast_hits_misses_and_validates_ray() {
        let mut session = McpSession::new();
        let (re, _) = call_tool(
            &mut session,
            1,
            "eval",
            &json!({
                "script": "hero = rounded_box(1, 2, 1, r=0.1) | mat(\"car_paint\") | align_y0() | place(0, 0, 0)\nsky(\"atmospheric\")\npoint_light(2, 3, 2, color=#ffaa44, intensity=4, range=10)"
            }),
        );
        assert_eq!(re["result"]["isError"], json!(false));

        let (r_hit, hit_payload) = call_tool(
            &mut session,
            2,
            "inspect",
            &json!({ "raycast": { "origin": [0.0, 1.0, 5.0], "dir": [0.0, 0.0, -1.0] } }),
        );
        assert_eq!(r_hit["result"]["isError"], json!(false));
        assert_eq!(hit_payload["raycast"]["hit"], json!(true));
        assert_eq!(hit_payload["raycast"]["entity"], json!("hero"));
        assert!(hit_payload["environment"].is_object());

        let (r_miss, miss_payload) = call_tool(
            &mut session,
            3,
            "inspect",
            &json!({ "raycast": { "origin": [0.0, 20.0, 5.0], "dir": [0.0, 0.0, -1.0] } }),
        );
        assert_eq!(r_miss["result"]["isError"], json!(false));
        assert_eq!(miss_payload["raycast"]["hit"], json!(false));
        assert!(miss_payload["raycast"]["entity"].is_null());

        let (r_bad, _) = call_tool(
            &mut session,
            4,
            "inspect",
            &json!({ "raycast": { "origin": [0.0, 0.0, 0.0], "dir": [0.0, 0.0, 0.0] } }),
        );
        assert_eq!(r_bad["result"]["isError"], json!(true));
    }

    #[test]
    fn mcp_export_pathtrace_png_renders_without_gpu() {
        let mut session = McpSession::new();
        let (re, _) = call_tool(
            &mut session,
            1,
            "eval",
            &json!({
                "script": "hero = box(1, 1, 1) | mat(tex=\"checker\") | align_y0()\nsky(\"atmospheric\")"
            }),
        );
        assert_eq!(re["result"]["isError"], json!(false));

        let tmp_png =
            std::env::temp_dir().join(format!("komyo_mcp_pathtrace_{}.png", std::process::id()));
        let (rp, payload) = call_tool(
            &mut session,
            2,
            "export",
            &json!({
                "format": "pathtrace_png",
                "path": tmp_png.to_string_lossy(),
                "width": 32,
                "height": 24,
                "spp": 2
            }),
        );
        assert_eq!(rp["result"]["isError"], json!(false));
        assert_eq!(payload["format"], json!("pathtrace_png"));
        assert_eq!(payload["width"], json!(32));
        assert_eq!(payload["height"], json!(24));
        assert_eq!(payload["spp"], json!(2));
        assert!(payload["rays_traced"].as_u64().unwrap_or(0) > 0);

        let png_bytes = fs::read(&tmp_png).expect("read pathtrace png");
        let _ = fs::remove_file(&tmp_png);
        assert!(
            png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
            "output must be a valid PNG file"
        );

        let (r_bad, _) = call_tool(
            &mut session,
            3,
            "export",
            &json!({
                "format": "pathtrace_png",
                "path": tmp_png.to_string_lossy(),
                "width": 32,
                "height": 24,
                "spp": 0
            }),
        );
        assert_eq!(r_bad["result"]["isError"], json!(true));
    }

    #[test]
    fn mcp_wave9_stage_ops_parent_visible_clip_hdr_and_shadow_size_work() {
        let mut session = McpSession::new();
        let (r_spawn, _) = call_tool(
            &mut session,
            1,
            "eval",
            &json!({
                "ops": [
                    { "op": "spawn", "id": "parent_box", "shape": { "type": "box", "size": [1.0, 1.0, 1.0] }, "at": [2.0, 0.5, 0.0] },
                    { "op": "spawn", "id": "child_orb", "shape": { "type": "sphere", "radius": 0.4 }, "at": [0.0, 1.0, 0.0] },
                    { "op": "spawn", "id": "solo", "shape": { "type": "box", "size": [1.0, 1.0, 1.0] }, "at": [-2.0, 0.5, 0.0] }
                ]
            }),
        );
        assert_eq!(r_spawn["result"]["isError"], json!(false));

        let (r_begin, _) = call_tool(&mut session, 2, "tx", &json!({ "action": "begin" }));
        assert_eq!(r_begin["result"]["isError"], json!(false));

        let (r_commit, _) = call_tool(
            &mut session,
            3,
            "tx",
            &json!({
                "action": "commit",
                "label": "wave9 ops",
                "ops": [
                    { "op": "parent", "id": "child_orb", "parent": "parent_box" },
                    { "op": "visible", "id": "parent_box", "visible": false },
                    { "op": "clip_planes", "planes": [[0.0, -1.0, 0.0, 0.0]] },
                    { "op": "hdr_studio", "intensity": 1.3, "rotation": 0.4 },
                    { "op": "shadow_size", "size": 2048 }
                ]
            }),
        );
        assert_eq!(r_commit["result"]["isError"], json!(false));
        assert_eq!(session.stage().environment().shadow_map_size, 2048);
        assert_eq!(session.stage().environment().clip_planes.len(), 1);
        assert_eq!(session.stage().environment().hdr_env_texture, Some(0));
        let scene = session.stage().to_scene().expect("scene compiles");
        assert_eq!(scene.instances.len(), 1, "hidden parent hides child too");

        // Cycle op through tx commit must fail cleanly without mutating state.
        let (r_cycle, cycle_payload) = call_tool(
            &mut session,
            4,
            "tx",
            &json!({
                "action": "commit",
                "ops": [{ "op": "parent", "id": "parent_box", "parent": "child_orb" }]
            }),
        );
        assert_eq!(r_cycle["result"]["isError"], json!(true));
        assert_eq!(cycle_payload["code"], json!("CYCLE_DETECTED"));
    }

    #[test]
    fn mcp_apex_v1_stage_ops_ksl_compile_and_splat_info_work() {
        let mut session = McpSession::new();
        let lava = preset_graph("lava").expect("lava");
        let crt = preset_graph("retro_crt").expect("retro_crt");

        let (r_ops, _) = call_tool(
            &mut session,
            1,
            "eval",
            &json!({
                "ops": [
                    { "op": "spawn", "id": "title", "shape": { "type": "text3d", "text": "KOMYO", "height": 1.0, "depth": 0.2, "bevel": 0.02 } },
                    { "op": "area_light", "position": [0.0, 3.0, 2.0], "direction": [0.0, -1.0, 0.0], "width": 2.0, "height": 1.0, "color": [1.0, 1.0, 1.0], "intensity": 5.0 },
                    { "op": "shadow_cascades", "count": 3 },
                    { "op": "point_shadow", "index": 0 },
                    { "op": "ssr", "intensity": 0.6, "max_steps": 32 },
                    { "op": "oit", "enabled": true },
                    { "op": "bloom_mip_levels", "levels": 4 },
                    { "op": "set_custom_shader", "slot": 0, "graph": lava },
                    { "op": "set_post_shader", "graph": crt },
                    { "op": "set_material", "id": "title", "material": { "custom_shader": 0, "custom_params": [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] } }
                ]
            }),
        );
        assert_eq!(r_ops["result"]["isError"], json!(false));
        assert_eq!(session.stage().environment().shadow_cascades, 3);
        assert_eq!(session.stage().environment().point_shadow_index, Some(0));
        assert!(session.stage().environment().oit_enabled);

        // Compile KSL presets via inspect and direct ksl_compile tool call.
        let (r_insp, insp) = call_tool(
            &mut session,
            2,
            "inspect",
            &json!({
                "ksl_compile": { "preset": "lava" },
                "splat_info": { "procedural": { "count": 64, "seed": 7 } }
            }),
        );
        assert_eq!(r_insp["result"]["isError"], json!(false));
        assert_eq!(insp["ksl_compile"]["kind"], json!("material"));
        assert_eq!(insp["ksl_compile"]["has_vertex_offset"], json!(true));
        assert!(
            insp["ksl_compile"]["glsl_vertex_fn"]
                .as_str()
                .expect("glsl")
                .contains("ksl_vertex_offset")
        );
        assert!(
            insp["ksl_compile"]["wgsl_fragment_fn"]
                .as_str()
                .expect("wgsl")
                .contains("ksl_eval_surface")
        );
        assert_eq!(insp["splat_info"]["count"], json!(64));
        assert!(insp["splat_info"]["memory_bytes"].as_u64().unwrap_or(0) > 0);
        assert_eq!(insp["custom_shaders"], json!([0]));
        assert_eq!(insp["post_shader"], json!("retro_crt"));

        // Direct ksl_compile on post shader preset + error on unknown preset.
        let (r_post, post_out) = call_tool(
            &mut session,
            3,
            "ksl_compile",
            &json!({ "preset": "retro_crt" }),
        );
        assert_eq!(r_post["result"]["isError"], json!(false));
        assert_eq!(post_out["kind"], json!("post"));
        assert!(
            post_out["wgsl_post_fn"]
                .as_str()
                .expect("wgsl post")
                .contains("ksl_eval_post")
        );

        let (r_bad_ksl, _) = call_tool(
            &mut session,
            4,
            "ksl_compile",
            &json!({ "preset": "does_not_exist" }),
        );
        assert_eq!(r_bad_ksl["result"]["isError"], json!(true));

        // Direct splat_info on a real .splat file on disk.
        #[cfg(not(target_arch = "wasm32"))]
        {
            let tmp_splat =
                std::env::temp_dir().join(format!("komyo_mcp_splat_{}.splat", std::process::id()));
            let cloud = SplatCloud::generate_procedural(32, 9);
            fs::write(&tmp_splat, cloud.to_splat_bytes()).expect("write splat");
            let (r_sp, sp_out) = call_tool(
                &mut session,
                5,
                "splat_info",
                &json!({ "path": tmp_splat.to_string_lossy() }),
            );
            let _ = fs::remove_file(&tmp_splat);
            assert_eq!(r_sp["result"]["isError"], json!(false));
            assert_eq!(sp_out["format"], json!("splat"));
            assert_eq!(sp_out["count"], json!(32));
            assert_eq!(sp_out["has_sh1"], json!(false));
        }
    }
}
