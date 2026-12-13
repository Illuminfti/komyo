//! Pure-Rust multi-format 3D asset loaders (`Wavefront OBJ/MTL`, `STL`, and `PLY` meshes).
//!
//! All loaders produce validated [`Scene`] values with linear colors, right-handed `+Y`-up
//! geometry, finite unit vertex normals, and zero external crate or GPU/browser dependencies.
#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};
use glam::{DVec3, Mat4, Vec3};

use crate::scene::{Geometry, Instance, Material, Scene, Vertex};

/// Upper bound on vertices per loaded asset (matches [`Scene::validate`]).
const MAX_VERTICES: usize = 2_000_000;
/// Upper bound on triangles per loaded asset (matches [`Scene::validate`] index limit).
const MAX_TRIANGLES: usize = 3_000_000;
/// Upper bound on triangle indices per loaded asset (matches [`Scene::validate`]).
const MAX_INDICES: usize = 9_000_000;
/// Default spatial vertex welding tolerance for `STL` triangle soups.
const STL_WELD_EPS: f64 = 1e-6;
/// Cell-width multiplier (`2.5 * eps`) ensuring every point within Euclidean distance `eps`
/// resides in the 8-cell octant neighborhood of its home cell.
const WELD_CELL_FACTOR: f64 = 2.5;
/// Maximum safe spatial-hash coordinate magnitude before clamping to `i64`.
const MAX_WELD_COORD: f64 = 9.0e15;
/// Squared double-area threshold below which a triangle is considered degenerate.
const DEGEN_AREA2_SQ: f64 = 1e-24;

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    let clamped = c.clamp(0.0, 1.0);
    if clamped <= 0.04045 {
        clamped / 12.92
    } else {
        ((clamped + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn srgb_to_linear_hdr(c: f32) -> f32 {
    let non_neg = c.max(0.0);
    if non_neg <= 0.04045 {
        non_neg / 12.92
    } else {
        ((non_neg + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f64_to_f32(value: f64) -> f32 {
    value as f32
}

#[inline]
fn usize_to_u32(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| anyhow::anyhow!("index {value} exceeds u32 capacity"))
}

#[inline]
fn parse_finite_f32(token: &str, label: &str) -> Result<f32> {
    let val: f32 = token
        .parse()
        .with_context(|| format!("invalid {label} float '{token}'"))?;
    ensure!(val.is_finite(), "non-finite {label} value '{token}'");
    Ok(val)
}

#[inline]
fn vec3_is_finite(v: [f32; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn read_f32_le(bytes: &[u8], offset: usize) -> Result<f32> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| anyhow::anyhow!("unexpected EOF reading f32 at offset {offset}"))?;
    let val = f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
    ensure!(val.is_finite(), "non-finite binary f32 at offset {offset}");
    Ok(val)
}

/// Join `\`-continued logical lines and strip UTF-8 BOM and `#` comments.
fn collect_obj_lines(text: &str) -> Vec<String> {
    let stripped = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut lines = Vec::new();
    let mut current = String::new();
    for raw_line in stripped.lines() {
        let without_comment = raw_line.split('#').next().unwrap_or("");
        let trimmed_end = without_comment.trim_end();
        if let Some(prefix) = trimmed_end.strip_suffix('\\') {
            current.push_str(prefix);
            current.push(' ');
        } else if current.is_empty() {
            let trimmed = trimmed_end.trim();
            if !trimmed.is_empty() {
                lines.push(trimmed.to_owned());
            }
        } else {
            current.push_str(trimmed_end);
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                lines.push(trimmed.to_owned());
            }
            current.clear();
        }
    }
    let trimmed = current.trim();
    if !trimmed.is_empty() {
        lines.push(trimmed.to_owned());
    }
    lines
}

fn parse_mtl_rgb(tokens: &[&str], label: &str) -> Result<[f32; 3]> {
    ensure!(
        !tokens.is_empty(),
        "MTL {label} requires at least one color component"
    );
    let r = parse_finite_f32(tokens[0], label)?;
    let (g, b) = if tokens.len() >= 3 {
        (
            parse_finite_f32(tokens[1], label)?,
            parse_finite_f32(tokens[2], label)?,
        )
    } else {
        (r, r)
    };
    Ok([r, g, b])
}

/// Parse Wavefront `.mtl` material definitions into a map keyed by material name.
fn parse_mtl(mtl_bytes: &[u8]) -> Result<HashMap<String, Material>> {
    let text = String::from_utf8_lossy(mtl_bytes);
    let lines = collect_obj_lines(&text);
    let mut materials: HashMap<String, Material> = HashMap::new();
    let mut current_name: Option<String> = None;
    let mut current_mat = Material::default();
    let mut has_explicit_pr = false;

    for line in &lines {
        let mut parts = line.split_ascii_whitespace();
        let Some(keyword) = parts.next() else {
            continue;
        };
        let lower = keyword.to_ascii_lowercase();
        if lower == "newmtl" {
            if let Some(prev_name) = current_name.take() {
                materials.insert(prev_name, current_mat);
            }
            let name = line[keyword.len()..].trim();
            ensure!(!name.is_empty(), "MTL newmtl directive requires a name");
            current_mat = Material {
                name: name.to_owned(),
                ..Material::default()
            };
            has_explicit_pr = false;
            current_name = Some(name.to_owned());
            continue;
        }

        if current_name.is_none() {
            continue;
        }

        let rest: Vec<&str> = parts.collect();
        match lower.as_str() {
            "kd" => {
                let rgb = parse_mtl_rgb(&rest, "Kd")?;
                current_mat.base_color[0] = srgb_to_linear(rgb[0]);
                current_mat.base_color[1] = srgb_to_linear(rgb[1]);
                current_mat.base_color[2] = srgb_to_linear(rgb[2]);
            }
            "ke" => {
                let rgb = parse_mtl_rgb(&rest, "Ke")?;
                current_mat.emissive = [
                    srgb_to_linear_hdr(rgb[0]),
                    srgb_to_linear_hdr(rgb[1]),
                    srgb_to_linear_hdr(rgb[2]),
                ];
            }
            "ns" if !rest.is_empty() => {
                let ns = parse_finite_f32(rest[0], "Ns")?;
                if !has_explicit_pr {
                    current_mat.roughness = (2.0 / (ns.max(0.0) + 2.0)).sqrt().clamp(0.04, 1.0);
                }
            }
            "pr" if !rest.is_empty() => {
                let pr = parse_finite_f32(rest[0], "Pr")?;
                current_mat.roughness = pr.clamp(0.0, 1.0);
                has_explicit_pr = true;
            }
            "pm" if !rest.is_empty() => {
                let pm = parse_finite_f32(rest[0], "Pm")?;
                current_mat.metallic = pm.clamp(0.0, 1.0);
            }
            "d" if !rest.is_empty() => {
                let val_tok = if rest[0].eq_ignore_ascii_case("-halo") && rest.len() >= 2 {
                    rest[1]
                } else {
                    rest[0]
                };
                let opacity = parse_finite_f32(val_tok, "d")?.clamp(0.0, 1.0);
                current_mat.base_color[3] = opacity;
                current_mat.blend = opacity < 0.999;
            }
            "tr" if !rest.is_empty() => {
                let transparency = parse_finite_f32(rest[0], "Tr")?;
                let opacity = (1.0 - transparency).clamp(0.0, 1.0);
                current_mat.base_color[3] = opacity;
                current_mat.blend = opacity < 0.999;
            }
            "ni" if !rest.is_empty() => {
                let ior = parse_finite_f32(rest[0], "Ni")?;
                current_mat.ior = ior.clamp(1.0, 2.5);
            }
            _ => {}
        }
    }

    if let Some(last_name) = current_name {
        materials.insert(last_name, current_mat);
    }

    Ok(materials)
}

fn resolve_obj_index(raw: isize, len: usize, kind: &str) -> Result<usize> {
    match raw.cmp(&0) {
        Ordering::Greater => {
            let idx = usize::try_from(raw - 1)
                .map_err(|_| anyhow::anyhow!("OBJ {kind} index {raw} overflow"))?;
            ensure!(
                idx < len,
                "OBJ {kind} index {raw} out of bounds (available: {len})"
            );
            Ok(idx)
        }
        Ordering::Less => {
            let back = raw.unsigned_abs();
            ensure!(
                back <= len,
                "OBJ relative {kind} index {raw} out of bounds (available: {len})"
            );
            Ok(len - back)
        }
        Ordering::Equal => bail!("OBJ {kind} index cannot be 0"),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ObjCorner {
    pos: usize,
    uv: Option<usize>,
    norm: Option<usize>,
}

fn parse_obj_corner(
    token: &str,
    pos_len: usize,
    uv_len: usize,
    norm_len: usize,
) -> Result<ObjCorner> {
    let mut parts = token.split('/');
    let p_str = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("OBJ face corner missing position index: '{token}'"))?;
    let p_raw: isize = p_str
        .parse()
        .with_context(|| format!("invalid OBJ position index '{p_str}'"))?;
    let pos = resolve_obj_index(p_raw, pos_len, "position")?;

    let uv = match parts.next() {
        Some(t_str) if !t_str.is_empty() => {
            let t_raw: isize = t_str
                .parse()
                .with_context(|| format!("invalid OBJ texcoord index '{t_str}'"))?;
            Some(resolve_obj_index(t_raw, uv_len, "texcoord")?)
        }
        _ => None,
    };

    let norm = match parts.next() {
        Some(n_str) if !n_str.is_empty() => {
            let n_raw: isize = n_str
                .parse()
                .with_context(|| format!("invalid OBJ normal index '{n_str}'"))?;
            Some(resolve_obj_index(n_raw, norm_len, "normal")?)
        }
        _ => None,
    };

    ensure!(
        parts.next().is_none(),
        "OBJ face corner has too many slash components: '{token}'"
    );

    Ok(ObjCorner { pos, uv, norm })
}

struct ObjBucket {
    material_name: String,
    vertices: Vec<Vertex>,
    vertex_pos_ids: Vec<usize>,
    vertex_has_norm: Vec<bool>,
    indices: Vec<u32>,
    corner_map: HashMap<ObjCorner, u32>,
}

impl ObjBucket {
    fn new(material_name: String) -> Self {
        Self {
            material_name,
            vertices: Vec::new(),
            vertex_pos_ids: Vec::new(),
            vertex_has_norm: Vec::new(),
            indices: Vec::new(),
            corner_map: HashMap::new(),
        }
    }

    fn intern_corner(
        &mut self,
        corner: ObjCorner,
        positions: &[[f32; 3]],
        colors: &[[f32; 4]],
        uvs: &[[f32; 2]],
        normals: &[[f32; 3]],
    ) -> Result<u32> {
        if let Some(&existing) = self.corner_map.get(&corner) {
            return Ok(existing);
        }
        ensure!(
            self.vertices.len() < MAX_VERTICES,
            "OBJ geometry exceeds maximum vertex limit ({MAX_VERTICES})"
        );
        let position = positions[corner.pos];
        let color = colors[corner.pos];
        let uv = corner.uv.map_or([0.0, 0.0], |idx| uvs[idx]);
        let (normal, has_norm) = if let Some(n_idx) = corner.norm {
            let n = Vec3::from_array(normals[n_idx]);
            if n.is_finite() && n.length_squared() > 1e-12 {
                (n.normalize().to_array(), true)
            } else {
                ([0.0, 0.0, 0.0], false)
            }
        } else {
            ([0.0, 0.0, 0.0], false)
        };
        let assigned = usize_to_u32(self.vertices.len())?;
        self.vertices.push(Vertex {
            position,
            normal,
            uv,
            color,
        });
        self.vertex_pos_ids.push(corner.pos);
        self.vertex_has_norm.push(has_norm);
        self.corner_map.insert(corner, assigned);
        Ok(assigned)
    }

    fn finalize_geometry(mut self) -> Geometry {
        if self.vertex_has_norm.iter().any(|&has| !has) {
            let mut accum: HashMap<usize, DVec3> = HashMap::with_capacity(self.vertices.len());
            for tri in self.indices.chunks_exact(3) {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                let p0 = DVec3::from_array(self.vertices[i0].position.map(f64::from));
                let p1 = DVec3::from_array(self.vertices[i1].position.map(f64::from));
                let p2 = DVec3::from_array(self.vertices[i2].position.map(f64::from));
                let area_n = (p1 - p0).cross(p2 - p0);
                if area_n.is_finite() {
                    *accum.entry(self.vertex_pos_ids[i0]).or_insert(DVec3::ZERO) += area_n;
                    *accum.entry(self.vertex_pos_ids[i1]).or_insert(DVec3::ZERO) += area_n;
                    *accum.entry(self.vertex_pos_ids[i2]).or_insert(DVec3::ZERO) += area_n;
                }
            }
            for ((vert, &pos_id), &has_norm) in self
                .vertices
                .iter_mut()
                .zip(&self.vertex_pos_ids)
                .zip(&self.vertex_has_norm)
            {
                if !has_norm {
                    let sum = accum.get(&pos_id).copied().unwrap_or(DVec3::ZERO);
                    vert.normal = if sum.is_finite() && sum.length_squared() > 1e-30 {
                        sum.normalize().as_vec3().to_array()
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                }
            }
        }
        Geometry {
            vertices: self.vertices,
            indices: self.indices,
        }
    }
}

fn parse_obj_vertex_line(
    parts: std::str::SplitAsciiWhitespace<'_>,
) -> Result<([f32; 3], [f32; 4])> {
    let coords: Vec<&str> = parts.collect();
    ensure!(coords.len() >= 3, "OBJ vertex requires x y z coordinates");
    let px = parse_finite_f32(coords[0], "vertex x")?;
    let py = parse_finite_f32(coords[1], "vertex y")?;
    let pz = parse_finite_f32(coords[2], "vertex z")?;
    let color = if coords.len() >= 6 {
        let cr = srgb_to_linear(parse_finite_f32(coords[3], "vertex r")?);
        let cg = srgb_to_linear(parse_finite_f32(coords[4], "vertex g")?);
        let cb = srgb_to_linear(parse_finite_f32(coords[5], "vertex b")?);
        [cr, cg, cb, 1.0]
    } else {
        [1.0, 1.0, 1.0, 1.0]
    };
    Ok(([px, py, pz], color))
}

fn assemble_obj_scene(
    buckets: Vec<ObjBucket>,
    mtl_lib: &HashMap<String, Material>,
    has_mtl: bool,
) -> Result<Scene> {
    let mut scene = Scene::default();
    let mut mat_indices: HashMap<String, usize> = HashMap::new();

    for bucket in buckets {
        if bucket.indices.is_empty() {
            continue;
        }
        let mat_key = bucket.material_name.clone();
        let mat_idx = if let Some(&existing) = mat_indices.get(&mat_key) {
            existing
        } else {
            let mat = if mat_key.is_empty() {
                Material {
                    name: "default".to_owned(),
                    ..Material::default()
                }
            } else if let Some(found) = mtl_lib.get(&mat_key) {
                found.clone()
            } else {
                if has_mtl {
                    scene.warnings.push(format!(
                        "OBJ material '{mat_key}' not found in supplied MTL; using default"
                    ));
                }
                Material {
                    name: mat_key.clone(),
                    ..Material::default()
                }
            };
            let idx = scene.materials.len();
            scene.materials.push(mat);
            mat_indices.insert(mat_key, idx);
            idx
        };

        let geom_idx = scene.geometries.len();
        scene.geometries.push(bucket.finalize_geometry());
        scene.instances.push(Instance {
            geometry: geom_idx,
            material: mat_idx,
            transform: Mat4::IDENTITY,
        });
    }

    ensure!(
        !scene.instances.is_empty(),
        "OBJ input produced zero valid triangles"
    );
    scene.validate()?;
    Ok(scene)
}

struct ObjPools {
    positions: Vec<[f32; 3]>,
    colors: Vec<[f32; 4]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
}

fn append_obj_face(
    parts: std::str::SplitAsciiWhitespace<'_>,
    pools: &ObjPools,
    bucket: &mut ObjBucket,
    face_corners: &mut Vec<ObjCorner>,
) -> Result<()> {
    face_corners.clear();
    for tok in parts {
        face_corners.push(parse_obj_corner(
            tok,
            pools.positions.len(),
            pools.uvs.len(),
            pools.normals.len(),
        )?);
    }
    ensure!(
        face_corners.len() >= 3,
        "OBJ face must contain at least 3 vertices"
    );
    let c0 = face_corners[0];
    for i in 1..(face_corners.len() - 1) {
        let c1 = face_corners[i];
        let c2 = face_corners[i + 1];
        if c0.pos == c1.pos || c1.pos == c2.pos || c2.pos == c0.pos {
            continue;
        }
        ensure!(
            bucket.indices.len() + 3 <= MAX_INDICES,
            "OBJ triangle count exceeds limit ({MAX_TRIANGLES})"
        );
        let i0 = bucket.intern_corner(
            c0,
            &pools.positions,
            &pools.colors,
            &pools.uvs,
            &pools.normals,
        )?;
        let i1 = bucket.intern_corner(
            c1,
            &pools.positions,
            &pools.colors,
            &pools.uvs,
            &pools.normals,
        )?;
        let i2 = bucket.intern_corner(
            c2,
            &pools.positions,
            &pools.colors,
            &pools.uvs,
            &pools.normals,
        )?;
        bucket.indices.extend([i0, i1, i2]);
    }
    Ok(())
}

/// Parse a Wavefront `.obj` mesh (and optional `.mtl` material library) into a validated [`Scene`].
///
/// Supports `v`, `vn`, `vt`, `f` (`v`, `v/vt`, `v//vn`, `v/vt/vn`), negative 1-based relative
/// indices, fan triangulation for quads and n-gons, `o`/`g` groups, and `usemtl`. Optional `.mtl`
/// materials support `newmtl`, `Kd` (`sRGB` to linear), `Ke` emissive, `Ns` shininess to roughness,
/// `d`/`Tr` opacity/blend, and `Pm`/`Pr` `PBR` extensions. Smooth vertex normals are computed
/// automatically when `vn` is absent.
///
/// # Errors
/// Returns an error if the `.obj` or `.mtl` syntax is malformed, references out-of-range indices,
/// contains non-finite numbers, exceeds scene resource limits, or produces zero triangles.
pub fn load_obj(bytes: &[u8], mtl_bytes: Option<&[u8]>) -> Result<Scene> {
    ensure!(!bytes.is_empty(), "OBJ input is empty");
    let mtl_lib = match mtl_bytes {
        Some(raw) => parse_mtl(raw)?,
        None => HashMap::new(),
    };

    let text = String::from_utf8_lossy(bytes);
    let lines = collect_obj_lines(&text);
    let mut pools = ObjPools {
        positions: Vec::new(),
        colors: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
    };

    let mut buckets: Vec<ObjBucket> = Vec::new();
    let mut bucket_lookup: HashMap<(String, String, String), usize> = HashMap::new();
    let mut cur_object = String::new();
    let mut cur_group = String::new();
    let mut cur_material = String::new();
    let mut face_corners: Vec<ObjCorner> = Vec::with_capacity(8);

    for line in &lines {
        let mut parts = line.split_ascii_whitespace();
        let Some(keyword) = parts.next() else {
            continue;
        };
        match keyword {
            "v" => {
                ensure!(
                    pools.positions.len() < MAX_VERTICES,
                    "OBJ vertex count exceeds limit ({MAX_VERTICES})"
                );
                let (pos, color) = parse_obj_vertex_line(parts)?;
                pools.positions.push(pos);
                pools.colors.push(color);
            }
            "vn" => {
                ensure!(
                    pools.normals.len() < MAX_VERTICES,
                    "OBJ normal count exceeds limit ({MAX_VERTICES})"
                );
                pools.normals.push(parse_vec3_tokens(&mut parts, "OBJ vn")?);
            }
            "vt" => {
                ensure!(
                    pools.uvs.len() < MAX_VERTICES,
                    "OBJ texcoord count exceeds limit ({MAX_VERTICES})"
                );
                let u = parse_finite_f32(
                    parts
                        .next()
                        .ok_or_else(|| anyhow::anyhow!("OBJ vt missing u"))?,
                    "texcoord u",
                )?;
                let v = match parts.next() {
                    Some(tok) => parse_finite_f32(tok, "texcoord v")?,
                    None => 0.0,
                };
                pools.uvs.push([u, v]);
            }
            "o" => {
                line[keyword.len()..].trim().clone_into(&mut cur_object);
                cur_group.clear();
            }
            "g" => {
                line[keyword.len()..].trim().clone_into(&mut cur_group);
            }
            "usemtl" => {
                line[keyword.len()..].trim().clone_into(&mut cur_material);
            }
            "f" => {
                let key = (cur_object.clone(), cur_group.clone(), cur_material.clone());
                let bucket_idx = if let Some(&idx) = bucket_lookup.get(&key) {
                    idx
                } else {
                    let idx = buckets.len();
                    buckets.push(ObjBucket::new(cur_material.clone()));
                    bucket_lookup.insert(key, idx);
                    idx
                };
                append_obj_face(parts, &pools, &mut buckets[bucket_idx], &mut face_corners)?;
            }
            _ => {}
        }
    }

    assemble_obj_scene(buckets, &mtl_lib, mtl_bytes.is_some())
}

fn parse_vec3_tokens(
    parts: &mut std::str::SplitAsciiWhitespace<'_>,
    label: &str,
) -> Result<[f32; 3]> {
    let vx = parse_finite_f32(
        parts
            .next()
            .ok_or_else(|| anyhow::anyhow!("{label} missing x"))?,
        label,
    )?;
    let vy = parse_finite_f32(
        parts
            .next()
            .ok_or_else(|| anyhow::anyhow!("{label} missing y"))?,
        label,
    )?;
    let vz = parse_finite_f32(
        parts
            .next()
            .ok_or_else(|| anyhow::anyhow!("{label} missing z"))?,
        label,
    )?;
    Ok([vx, vy, vz])
}

// ---------------------------------------------------------------------------
// STL loader (binary & ASCII auto-detection + spatial vertex welding)
// ---------------------------------------------------------------------------

struct RawStlTriangle {
    normal: [f32; 3],
    verts: [[f32; 3]; 3],
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn weld_cell_coord(value: f64, inv_cell_width: f64) -> (i64, i64) {
    let scaled = (value * inv_cell_width).clamp(-MAX_WELD_COORD, MAX_WELD_COORD);
    let base_f = scaled.floor();
    let base = base_f as i64;
    let step = if scaled - base_f < 0.5 { -1 } else { 1 };
    (base, step)
}

struct SpatialVertexWeld {
    inv_cell_width: f64,
    eps_sq: f64,
    heads: HashMap<(i64, i64, i64), u32>,
    next: Vec<u32>,
    reps: Vec<DVec3>,
    sums: Vec<DVec3>,
    counts: Vec<u32>,
}

impl SpatialVertexWeld {
    fn with_capacity(eps: f64, capacity: usize) -> Self {
        let cell_width = eps * WELD_CELL_FACTOR;
        Self {
            inv_cell_width: 1.0 / cell_width,
            eps_sq: eps * eps,
            heads: HashMap::with_capacity(capacity),
            next: Vec::with_capacity(capacity),
            reps: Vec::with_capacity(capacity),
            sums: Vec::with_capacity(capacity),
            counts: Vec::with_capacity(capacity),
        }
    }

    fn find_in_cell(&self, key: (i64, i64, i64), pos: DVec3) -> Option<u32> {
        let mut cursor = self.heads.get(&key).copied().unwrap_or(u32::MAX);
        while cursor != u32::MAX {
            let idx = cursor as usize;
            if self.reps[idx].distance_squared(pos) <= self.eps_sq {
                return Some(cursor);
            }
            cursor = self.next[idx];
        }
        None
    }

    fn intern(&mut self, pos: DVec3) -> Result<u32> {
        let (cx, dx) = weld_cell_coord(pos.x, self.inv_cell_width);
        let (cy, dy) = weld_cell_coord(pos.y, self.inv_cell_width);
        let (cz, dz) = weld_cell_coord(pos.z, self.inv_cell_width);

        let home = (cx, cy, cz);
        let candidates = [
            home,
            (cx + dx, cy, cz),
            (cx, cy + dy, cz),
            (cx, cy, cz + dz),
            (cx + dx, cy + dy, cz),
            (cx + dx, cy, cz + dz),
            (cx, cy + dy, cz + dz),
            (cx + dx, cy + dy, cz + dz),
        ];
        for cell in candidates {
            if let Some(id) = self.find_in_cell(cell, pos) {
                let idx = id as usize;
                self.sums[idx] += pos;
                self.counts[idx] = self.counts[idx].saturating_add(1);
                return Ok(id);
            }
        }

        ensure!(
            self.reps.len() < MAX_VERTICES,
            "STL welded vertex count exceeds limit ({MAX_VERTICES})"
        );
        let id = usize_to_u32(self.reps.len())?;
        self.reps.push(pos);
        self.sums.push(pos);
        self.counts.push(1);
        let prev = self.heads.insert(home, id).unwrap_or(u32::MAX);
        self.next.push(prev);
        Ok(id)
    }

    fn averaged_position(&self, id: usize) -> [f32; 3] {
        let inv = 1.0 / f64::from(self.counts[id].max(1));
        let p = self.sums[id] * inv;
        [f64_to_f32(p.x), f64_to_f32(p.y), f64_to_f32(p.z)]
    }
}

fn parse_binary_stl(bytes: &[u8], tri_count: usize) -> Result<(String, Vec<RawStlTriangle>)> {
    ensure!(
        tri_count <= MAX_TRIANGLES,
        "binary STL triangle count {tri_count} exceeds limit ({MAX_TRIANGLES})"
    );
    let header_str = String::from_utf8_lossy(&bytes[..80]);
    let name = header_str
        .trim_matches(|c: char| c == '\0' || c.is_ascii_whitespace())
        .chars()
        .take(64)
        .filter(|c| !c.is_control())
        .collect::<String>();
    let mesh_name = if name.is_empty() {
        "stl_mesh".to_owned()
    } else {
        name
    };

    let mut tris = Vec::with_capacity(tri_count);
    let mut offset = 84;
    for _ in 0..tri_count {
        let nx = f32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]);
        let ny = f32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]);
        let nz = f32::from_le_bytes([
            bytes[offset + 8],
            bytes[offset + 9],
            bytes[offset + 10],
            bytes[offset + 11],
        ]);
        let v0 = [
            read_f32_le(bytes, offset + 12)?,
            read_f32_le(bytes, offset + 16)?,
            read_f32_le(bytes, offset + 20)?,
        ];
        let v1 = [
            read_f32_le(bytes, offset + 24)?,
            read_f32_le(bytes, offset + 28)?,
            read_f32_le(bytes, offset + 32)?,
        ];
        let v2 = [
            read_f32_le(bytes, offset + 36)?,
            read_f32_le(bytes, offset + 40)?,
            read_f32_le(bytes, offset + 44)?,
        ];
        let normal = if vec3_is_finite([nx, ny, nz]) {
            [nx, ny, nz]
        } else {
            [0.0, 0.0, 0.0]
        };
        tris.push(RawStlTriangle {
            normal,
            verts: [v0, v1, v2],
        });
        offset += 50;
    }

    Ok((mesh_name, tris))
}

fn parse_ascii_stl(bytes: &[u8]) -> Result<(String, Vec<RawStlTriangle>)> {
    let text = std::str::from_utf8(bytes)
        .context("STL data is neither valid binary STL nor valid UTF-8 ASCII STL")?;
    let stripped = text.strip_prefix('\u{feff}').unwrap_or(text);

    let mut solid_name = String::new();
    let mut saw_solid = false;
    let mut cur_normal = [0.0_f32; 3];
    let mut loop_verts: Vec<[f32; 3]> = Vec::with_capacity(4);
    let mut in_loop = false;
    let mut tris = Vec::new();

    for raw_line in stripped.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_ascii_whitespace();
        let Some(first) = parts.next() else {
            continue;
        };
        if first.eq_ignore_ascii_case("solid") {
            saw_solid = true;
            if solid_name.is_empty() {
                line[first.len()..].trim().clone_into(&mut solid_name);
            }
        } else if first.eq_ignore_ascii_case("facet") {
            let second = parts.next().unwrap_or("");
            ensure!(
                second.eq_ignore_ascii_case("normal"),
                "ASCII STL expected 'facet normal', got '{line}'"
            );
            cur_normal = parse_vec3_tokens(&mut parts, "ASCII STL facet normal")?;
        } else if first.eq_ignore_ascii_case("outer") {
            let second = parts.next().unwrap_or("");
            ensure!(
                second.eq_ignore_ascii_case("loop"),
                "ASCII STL expected 'outer loop', got '{line}'"
            );
            loop_verts.clear();
            in_loop = true;
        } else if first.eq_ignore_ascii_case("vertex") {
            ensure!(in_loop, "ASCII STL vertex outside outer loop");
            loop_verts.push(parse_vec3_tokens(&mut parts, "ASCII STL vertex")?);
        } else if first.eq_ignore_ascii_case("endloop") {
            ensure!(in_loop, "ASCII STL unexpected endloop");
            ensure!(
                loop_verts.len() >= 3,
                "ASCII STL loop requires at least 3 vertices"
            );
            for i in 1..(loop_verts.len() - 1) {
                ensure!(
                    tris.len() < MAX_TRIANGLES,
                    "ASCII STL triangle count exceeds limit ({MAX_TRIANGLES})"
                );
                tris.push(RawStlTriangle {
                    normal: cur_normal,
                    verts: [loop_verts[0], loop_verts[i], loop_verts[i + 1]],
                });
            }
            loop_verts.clear();
            in_loop = false;
        }
    }

    ensure!(saw_solid, "ASCII STL missing 'solid' header");
    ensure!(!tris.is_empty(), "ASCII STL contains zero triangles");
    if solid_name.is_empty() {
        "stl_mesh".clone_into(&mut solid_name);
    }
    Ok((solid_name, tris))
}

/// Parse a binary or ASCII `.stl` mesh into a validated [`Scene`].
///
/// Automatically detects binary `STL` (`bytes.len() == 84 + 50 * tri_count` with `tri_count > 0`)
/// versus ASCII `STL`, computes clean outward normals whenever stored facet normals are zero,
/// and spatially welds coincident vertices within `1e-6`.
///
/// # Errors
/// Returns an error if the input is empty, malformed, exceeds resource limits, or contains
/// zero non-degenerate triangles.
pub fn load_stl(bytes: &[u8]) -> Result<Scene> {
    ensure!(!bytes.is_empty(), "STL input is empty");

    let binary_tri_count = if bytes.len() >= 84 {
        let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]);
        let expected = u64::from(count)
            .checked_mul(50)
            .and_then(|n| n.checked_add(84));
        if count > 0 && expected == u64::try_from(bytes.len()).ok() {
            Some(count as usize)
        } else {
            None
        }
    } else {
        None
    };

    let (mesh_name, raw_tris) = match binary_tri_count {
        Some(count) => parse_binary_stl(bytes, count)?,
        None => parse_ascii_stl(bytes)?,
    };

    let mut weld = SpatialVertexWeld::with_capacity(STL_WELD_EPS, raw_tris.len());
    let mut raw_indices: Vec<u32> = Vec::with_capacity(raw_tris.len() * 3);
    let mut normal_accum: Vec<DVec3> = Vec::new();

    for tri in &raw_tris {
        let p0 = DVec3::from_array(tri.verts[0].map(f64::from));
        let p1 = DVec3::from_array(tri.verts[1].map(f64::from));
        let p2 = DVec3::from_array(tri.verts[2].map(f64::from));
        let geo_cross = (p1 - p0).cross(p2 - p0);
        let area2_sq = geo_cross.length_squared();
        if !area2_sq.is_finite() || area2_sq <= DEGEN_AREA2_SQ {
            continue;
        }
        let i0 = weld.intern(p0)?;
        let i1 = weld.intern(p1)?;
        let i2 = weld.intern(p2)?;
        if i0 == i1 || i1 == i2 || i2 == i0 {
            continue;
        }

        if normal_accum.len() < weld.reps.len() {
            normal_accum.resize(weld.reps.len(), DVec3::ZERO);
        }

        let stored = DVec3::from_array(tri.normal.map(f64::from));
        let weighted_n = if stored.is_finite() && stored.length_squared() > 1e-12 {
            stored.normalize() * area2_sq.sqrt()
        } else {
            geo_cross
        };
        normal_accum[i0 as usize] += weighted_n;
        normal_accum[i1 as usize] += weighted_n;
        normal_accum[i2 as usize] += weighted_n;
        raw_indices.extend([i0, i1, i2]);
    }

    ensure!(
        !raw_indices.is_empty(),
        "STL input produced zero non-degenerate triangles"
    );

    let mut compact_map = vec![u32::MAX; weld.reps.len()];
    let mut vertices = Vec::with_capacity(weld.reps.len());
    let mut indices = Vec::with_capacity(raw_indices.len());
    for old_id in raw_indices {
        let slot = &mut compact_map[old_id as usize];
        let new_id = if *slot == u32::MAX {
            let assigned = usize_to_u32(vertices.len())?;
            *slot = assigned;
            let n_sum = normal_accum[old_id as usize];
            let normal = if n_sum.is_finite() && n_sum.length_squared() > 1e-30 {
                n_sum.normalize().as_vec3().to_array()
            } else {
                [0.0, 1.0, 0.0]
            };
            vertices.push(Vertex {
                position: weld.averaged_position(old_id as usize),
                normal,
                uv: [0.0, 0.0],
                color: [1.0, 1.0, 1.0, 1.0],
            });
            assigned
        } else {
            *slot
        };
        indices.push(new_id);
    }

    let scene = Scene {
        geometries: vec![Geometry { vertices, indices }],
        materials: vec![Material {
            name: mesh_name,
            ..Material::default()
        }],
        instances: vec![Instance {
            geometry: 0,
            material: 0,
            transform: Mat4::IDENTITY,
        }],
        ..Scene::default()
    };
    scene.validate()?;
    Ok(scene)
}

// ---------------------------------------------------------------------------
// PLY mesh loader (ASCII 1.0 and binary_little_endian / binary_big_endian 1.0)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum PlyFormat {
    Ascii,
    BinaryLe,
    BinaryBe,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PlyScalarType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl PlyScalarType {
    fn parse(name: &str) -> Result<Self> {
        match name {
            "char" | "int8" => Ok(Self::I8),
            "uchar" | "uint8" => Ok(Self::U8),
            "short" | "int16" => Ok(Self::I16),
            "ushort" | "uint16" => Ok(Self::U16),
            "int" | "int32" => Ok(Self::I32),
            "uint" | "uint32" => Ok(Self::U32),
            "float" | "float32" => Ok(Self::F32),
            "double" | "float64" => Ok(Self::F64),
            other => bail!("unsupported PLY scalar type '{other}'"),
        }
    }

    const fn byte_size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

#[derive(Clone, Copy)]
enum PlyValue {
    I8(i8),
    U8(u8),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    F32(f32),
    F64(f64),
}

impl PlyValue {
    #[allow(clippy::cast_precision_loss)]
    fn as_f32(self) -> Result<f32> {
        let val = match self {
            Self::I8(v) => f32::from(v),
            Self::U8(v) => f32::from(v),
            Self::I16(v) => f32::from(v),
            Self::U16(v) => f32::from(v),
            Self::I32(v) => v as f32,
            Self::U32(v) => v as f32,
            Self::F32(v) => v,
            Self::F64(v) => f64_to_f32(v),
        };
        ensure!(val.is_finite(), "non-finite PLY floating-point value");
        Ok(val)
    }

    fn as_usize(self) -> Result<usize> {
        match self {
            Self::I8(v) => usize::try_from(v).context("negative PLY integer index"),
            Self::U8(v) => Ok(usize::from(v)),
            Self::I16(v) => usize::try_from(v).context("negative PLY integer index"),
            Self::U16(v) => Ok(usize::from(v)),
            Self::I32(v) => usize::try_from(v).context("negative PLY integer index"),
            Self::U32(v) => usize::try_from(v).context("PLY u32 index overflow"),
            Self::F32(_) | Self::F64(_) => bail!("PLY index or list count must be an integer type"),
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn as_color_channel(self, is_alpha: bool) -> Result<f32> {
        let normalized = match self {
            Self::U8(v) => f32::from(v) / 255.0,
            Self::I8(v) => (f32::from(v.max(0)) / 127.0).clamp(0.0, 1.0),
            Self::U16(v) => f32::from(v) / 65535.0,
            Self::I16(v) => (f32::from(v.max(0)) / 32767.0).clamp(0.0, 1.0),
            Self::I32(v) => (v.max(0) as f32 / 255.0).clamp(0.0, 1.0),
            Self::U32(v) => (v as f32 / 255.0).clamp(0.0, 1.0),
            Self::F32(v) => {
                ensure!(v.is_finite(), "non-finite PLY color channel");
                v.clamp(0.0, 1.0)
            }
            Self::F64(v) => {
                ensure!(v.is_finite(), "non-finite PLY color channel");
                f64_to_f32(v).clamp(0.0, 1.0)
            }
        };
        if is_alpha {
            Ok(normalized)
        } else {
            Ok(srgb_to_linear(normalized))
        }
    }
}

enum PlyProperty {
    Scalar {
        ty: PlyScalarType,
        name: String,
    },
    List {
        count_ty: PlyScalarType,
        item_ty: PlyScalarType,
        name: String,
    },
}

struct PlyElement {
    name: String,
    count: usize,
    properties: Vec<PlyProperty>,
}

struct PlyHeader {
    format: PlyFormat,
    elements: Vec<PlyElement>,
    data_offset: usize,
}

fn parse_ply_property(parts: &mut std::str::SplitAsciiWhitespace<'_>) -> Result<PlyProperty> {
    let first_tok = parts
        .next()
        .ok_or_else(|| anyhow::anyhow!("PLY property missing type"))?;
    if first_tok == "list" {
        let count_ty = PlyScalarType::parse(
            parts
                .next()
                .ok_or_else(|| anyhow::anyhow!("PLY list property missing count type"))?,
        )?;
        let item_ty = PlyScalarType::parse(
            parts
                .next()
                .ok_or_else(|| anyhow::anyhow!("PLY list property missing item type"))?,
        )?;
        let prop_name = parts
            .next()
            .ok_or_else(|| anyhow::anyhow!("PLY list property missing name"))?;
        Ok(PlyProperty::List {
            count_ty,
            item_ty,
            name: prop_name.to_owned(),
        })
    } else {
        let ty = PlyScalarType::parse(first_tok)?;
        let prop_name = parts
            .next()
            .ok_or_else(|| anyhow::anyhow!("PLY scalar property missing name"))?;
        Ok(PlyProperty::Scalar {
            ty,
            name: prop_name.to_owned(),
        })
    }
}

fn parse_ply_header(bytes: &[u8]) -> Result<PlyHeader> {
    let mut cursor = 0_usize;
    let mut first_line = true;
    let mut format: Option<PlyFormat> = None;
    let mut elements: Vec<PlyElement> = Vec::new();
    let mut saw_end_header = false;

    while cursor < bytes.len() {
        let line_start = cursor;
        while cursor < bytes.len() && bytes[cursor] != b'\n' {
            cursor += 1;
        }
        let line_end = cursor;
        if cursor < bytes.len() && bytes[cursor] == b'\n' {
            cursor += 1;
        }
        let raw_slice = bytes[line_start..line_end]
            .strip_suffix(b"\r")
            .unwrap_or(&bytes[line_start..line_end]);
        let line = std::str::from_utf8(raw_slice)
            .context("PLY header contains non-UTF-8 bytes")?
            .trim();

        if first_line {
            let cleaned = line.strip_prefix('\u{feff}').unwrap_or(line);
            ensure!(cleaned == "ply", "PLY file must begin with 'ply'");
            first_line = false;
            continue;
        }
        if line.is_empty() {
            continue;
        }
        if line == "end_header" {
            saw_end_header = true;
            break;
        }

        let mut parts = line.split_ascii_whitespace();
        let Some(keyword) = parts.next() else {
            continue;
        };
        match keyword {
            "format" => {
                let fmt_name = parts
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("PLY format directive missing format kind"))?;
                let _version = parts
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("PLY format directive missing version"))?;
                format = Some(match fmt_name {
                    "ascii" => PlyFormat::Ascii,
                    "binary_little_endian" => PlyFormat::BinaryLe,
                    "binary_big_endian" => PlyFormat::BinaryBe,
                    other => bail!("unsupported PLY format '{other}'"),
                });
            }
            "element" => {
                let name = parts
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("PLY element directive missing name"))?;
                let count_str = parts
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("PLY element directive missing count"))?;
                let count: usize = count_str
                    .parse()
                    .with_context(|| format!("invalid PLY element count '{count_str}'"))?;
                if name == "vertex" {
                    ensure!(
                        count <= MAX_VERTICES,
                        "PLY vertex count {count} exceeds limit ({MAX_VERTICES})"
                    );
                } else if name == "face" {
                    ensure!(
                        count <= MAX_TRIANGLES,
                        "PLY face count {count} exceeds limit ({MAX_TRIANGLES})"
                    );
                }
                elements.push(PlyElement {
                    name: name.to_owned(),
                    count,
                    properties: Vec::new(),
                });
            }
            "property" => {
                let elem = elements
                    .last_mut()
                    .ok_or_else(|| anyhow::anyhow!("PLY property appeared before any element"))?;
                elem.properties.push(parse_ply_property(&mut parts)?);
            }
            _ => {}
        }
    }

    ensure!(saw_end_header, "PLY file missing 'end_header'");
    let format = format.ok_or_else(|| anyhow::anyhow!("PLY header missing 'format' directive"))?;
    Ok(PlyHeader {
        format,
        elements,
        data_offset: cursor,
    })
}

#[derive(Clone, Copy)]
enum VertexPropRole {
    PosX,
    PosY,
    PosZ,
    NormX,
    NormY,
    NormZ,
    UvU,
    UvV,
    Red,
    Green,
    Blue,
    Alpha,
    Skip,
}

fn classify_vertex_prop(name: &str) -> VertexPropRole {
    match name {
        "x" => VertexPropRole::PosX,
        "y" => VertexPropRole::PosY,
        "z" => VertexPropRole::PosZ,
        "nx" => VertexPropRole::NormX,
        "ny" => VertexPropRole::NormY,
        "nz" => VertexPropRole::NormZ,
        "s" | "u" | "texture_u" => VertexPropRole::UvU,
        "t" | "v" | "texture_v" => VertexPropRole::UvV,
        "red" | "r" => VertexPropRole::Red,
        "green" | "g" => VertexPropRole::Green,
        "blue" | "b" => VertexPropRole::Blue,
        "alpha" | "a" => VertexPropRole::Alpha,
        _ => VertexPropRole::Skip,
    }
}

fn read_ply_scalar_binary(
    data: &[u8],
    cursor: &mut usize,
    ty: PlyScalarType,
    big_endian: bool,
) -> Result<PlyValue> {
    let size = ty.byte_size();
    let slice = data
        .get(*cursor..*cursor + size)
        .ok_or_else(|| anyhow::anyhow!("unexpected EOF in binary PLY payload"))?;
    *cursor += size;
    let val = match ty {
        PlyScalarType::I8 => PlyValue::I8(slice[0].cast_signed()),
        PlyScalarType::U8 => PlyValue::U8(slice[0]),
        PlyScalarType::I16 => {
            let b = [slice[0], slice[1]];
            PlyValue::I16(if big_endian {
                i16::from_be_bytes(b)
            } else {
                i16::from_le_bytes(b)
            })
        }
        PlyScalarType::U16 => {
            let b = [slice[0], slice[1]];
            PlyValue::U16(if big_endian {
                u16::from_be_bytes(b)
            } else {
                u16::from_le_bytes(b)
            })
        }
        PlyScalarType::I32 => {
            let b = [slice[0], slice[1], slice[2], slice[3]];
            PlyValue::I32(if big_endian {
                i32::from_be_bytes(b)
            } else {
                i32::from_le_bytes(b)
            })
        }
        PlyScalarType::U32 => {
            let b = [slice[0], slice[1], slice[2], slice[3]];
            PlyValue::U32(if big_endian {
                u32::from_be_bytes(b)
            } else {
                u32::from_le_bytes(b)
            })
        }
        PlyScalarType::F32 => {
            let b = [slice[0], slice[1], slice[2], slice[3]];
            PlyValue::F32(if big_endian {
                f32::from_be_bytes(b)
            } else {
                f32::from_le_bytes(b)
            })
        }
        PlyScalarType::F64 => {
            let b = [
                slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
            ];
            PlyValue::F64(if big_endian {
                f64::from_be_bytes(b)
            } else {
                f64::from_le_bytes(b)
            })
        }
    };
    Ok(val)
}

fn parse_ply_scalar_ascii(token: &str, ty: PlyScalarType) -> Result<PlyValue> {
    let err = || format!("invalid ASCII PLY token '{token}'");
    Ok(match ty {
        PlyScalarType::I8 => PlyValue::I8(token.parse().with_context(err)?),
        PlyScalarType::U8 => PlyValue::U8(token.parse().with_context(err)?),
        PlyScalarType::I16 => PlyValue::I16(token.parse().with_context(err)?),
        PlyScalarType::U16 => PlyValue::U16(token.parse().with_context(err)?),
        PlyScalarType::I32 => PlyValue::I32(token.parse().with_context(err)?),
        PlyScalarType::U32 => PlyValue::U32(token.parse().with_context(err)?),
        PlyScalarType::F32 => PlyValue::F32(token.parse().with_context(err)?),
        PlyScalarType::F64 => PlyValue::F64(token.parse().with_context(err)?),
    })
}

enum PlyReader<'a> {
    Ascii {
        tokens: std::str::SplitAsciiWhitespace<'a>,
    },
    Binary {
        data: &'a [u8],
        cursor: usize,
        big_endian: bool,
    },
}

impl<'a> PlyReader<'a> {
    fn new(format: PlyFormat, payload: &'a [u8]) -> Result<Self> {
        match format {
            PlyFormat::Ascii => {
                let text = std::str::from_utf8(payload)
                    .context("ASCII PLY payload contains invalid UTF-8")?;
                Ok(Self::Ascii {
                    tokens: text.split_ascii_whitespace(),
                })
            }
            PlyFormat::BinaryLe => Ok(Self::Binary {
                data: payload,
                cursor: 0,
                big_endian: false,
            }),
            PlyFormat::BinaryBe => Ok(Self::Binary {
                data: payload,
                cursor: 0,
                big_endian: true,
            }),
        }
    }

    fn read_scalar(&mut self, ty: PlyScalarType) -> Result<PlyValue> {
        match self {
            Self::Ascii { tokens } => {
                let tok = tokens
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("unexpected EOF in ASCII PLY payload"))?;
                parse_ply_scalar_ascii(tok, ty)
            }
            Self::Binary {
                data,
                cursor,
                big_endian,
            } => read_ply_scalar_binary(data, cursor, ty, *big_endian),
        }
    }

    fn skip_property(&mut self, prop: &PlyProperty) -> Result<()> {
        match *prop {
            PlyProperty::Scalar { ty, .. } => {
                let _ = self.read_scalar(ty)?;
            }
            PlyProperty::List {
                count_ty, item_ty, ..
            } => {
                let count = self.read_scalar(count_ty)?.as_usize()?;
                ensure!(
                    count <= MAX_VERTICES,
                    "PLY list property length {count} too large"
                );
                for _ in 0..count {
                    let _ = self.read_scalar(item_ty)?;
                }
            }
        }
        Ok(())
    }
}

fn read_ply_vertices(
    elem: &PlyElement,
    reader: &mut PlyReader<'_>,
) -> Result<(Vec<Vertex>, bool, bool)> {
    let roles: Vec<Option<VertexPropRole>> = elem
        .properties
        .iter()
        .map(|prop| match prop {
            PlyProperty::Scalar { name, .. } => Some(classify_vertex_prop(name)),
            PlyProperty::List { .. } => None,
        })
        .collect();

    let has_x = roles
        .iter()
        .any(|r| matches!(r, Some(VertexPropRole::PosX)));
    let has_y = roles
        .iter()
        .any(|r| matches!(r, Some(VertexPropRole::PosY)));
    let has_z = roles
        .iter()
        .any(|r| matches!(r, Some(VertexPropRole::PosZ)));
    ensure!(
        has_x && has_y && has_z,
        "PLY vertex element must define x, y, and z properties"
    );
    let has_normals = roles
        .iter()
        .any(|r| matches!(r, Some(VertexPropRole::NormX)))
        && roles
            .iter()
            .any(|r| matches!(r, Some(VertexPropRole::NormY)))
        && roles
            .iter()
            .any(|r| matches!(r, Some(VertexPropRole::NormZ)));
    let has_alpha = roles
        .iter()
        .any(|r| matches!(r, Some(VertexPropRole::Alpha)));

    let mut vertices = Vec::with_capacity(elem.count);
    for _ in 0..elem.count {
        let mut vert = Vertex {
            position: [0.0; 3],
            normal: [0.0; 3],
            uv: [0.0; 2],
            color: [1.0, 1.0, 1.0, 1.0],
        };
        for (prop, &role) in elem.properties.iter().zip(&roles) {
            match (prop, role) {
                (PlyProperty::Scalar { ty, .. }, Some(r)) => {
                    let val = reader.read_scalar(*ty)?;
                    match r {
                        VertexPropRole::PosX => vert.position[0] = val.as_f32()?,
                        VertexPropRole::PosY => vert.position[1] = val.as_f32()?,
                        VertexPropRole::PosZ => vert.position[2] = val.as_f32()?,
                        VertexPropRole::NormX => vert.normal[0] = val.as_f32()?,
                        VertexPropRole::NormY => vert.normal[1] = val.as_f32()?,
                        VertexPropRole::NormZ => vert.normal[2] = val.as_f32()?,
                        VertexPropRole::UvU => vert.uv[0] = val.as_f32()?,
                        VertexPropRole::UvV => vert.uv[1] = val.as_f32()?,
                        VertexPropRole::Red => vert.color[0] = val.as_color_channel(false)?,
                        VertexPropRole::Green => vert.color[1] = val.as_color_channel(false)?,
                        VertexPropRole::Blue => vert.color[2] = val.as_color_channel(false)?,
                        VertexPropRole::Alpha => vert.color[3] = val.as_color_channel(true)?,
                        VertexPropRole::Skip => {}
                    }
                }
                _ => reader.skip_property(prop)?,
            }
        }
        vertices.push(vert);
    }

    Ok((vertices, has_normals, has_alpha))
}

fn read_ply_faces(
    elem: &PlyElement,
    reader: &mut PlyReader<'_>,
    vertex_count: usize,
) -> Result<Vec<u32>> {
    let mut indices = Vec::with_capacity(elem.count.saturating_mul(3).min(MAX_INDICES));
    let mut poly: Vec<u32> = Vec::with_capacity(8);

    for _ in 0..elem.count {
        for prop in &elem.properties {
            if let PlyProperty::List {
                count_ty,
                item_ty,
                name,
            } = prop
                && (name == "vertex_indices" || name == "vertex_index")
            {
                let count = reader.read_scalar(*count_ty)?.as_usize()?;
                ensure!(
                    count <= 65_536,
                    "PLY face polygon has excessive vertex count ({count})"
                );
                poly.clear();
                for _ in 0..count {
                    let v_idx = reader.read_scalar(*item_ty)?.as_usize()?;
                    ensure!(
                        v_idx < vertex_count,
                        "PLY face vertex index {v_idx} out of bounds (vertices: {vertex_count})"
                    );
                    poly.push(usize_to_u32(v_idx)?);
                }
                if poly.len() >= 3 {
                    let i0 = poly[0];
                    for k in 1..(poly.len() - 1) {
                        let i1 = poly[k];
                        let i2 = poly[k + 1];
                        if i0 == i1 || i1 == i2 || i2 == i0 {
                            continue;
                        }
                        ensure!(
                            indices.len() + 3 <= MAX_INDICES,
                            "PLY triangle count exceeds limit ({MAX_TRIANGLES})"
                        );
                        indices.extend([i0, i1, i2]);
                    }
                }
            } else {
                reader.skip_property(prop)?;
            }
        }
    }

    Ok(indices)
}

fn fill_missing_smooth_normals(vertices: &mut [Vertex], indices: &[u32], has_normals: bool) {
    let mut needs_smooth = !has_normals;
    if has_normals {
        for v in vertices.iter_mut() {
            let n = Vec3::from_array(v.normal);
            if n.is_finite() && n.length_squared() > 1e-12 {
                v.normal = n.normalize().to_array();
            } else {
                v.normal = [0.0; 3];
                needs_smooth = true;
            }
        }
    }
    if !needs_smooth {
        return;
    }

    let mut accum = vec![DVec3::ZERO; vertices.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = DVec3::from_array(vertices[i0].position.map(f64::from));
        let p1 = DVec3::from_array(vertices[i1].position.map(f64::from));
        let p2 = DVec3::from_array(vertices[i2].position.map(f64::from));
        let area_n = (p1 - p0).cross(p2 - p0);
        if area_n.is_finite() {
            accum[i0] += area_n;
            accum[i1] += area_n;
            accum[i2] += area_n;
        }
    }

    for (v, n_sum) in vertices.iter_mut().zip(accum) {
        let existing = Vec3::from_array(v.normal);
        if has_normals && existing.length_squared() > 1e-12 {
            continue;
        }
        v.normal = if n_sum.is_finite() && n_sum.length_squared() > 1e-30 {
            n_sum.normalize().as_vec3().to_array()
        } else {
            [0.0, 1.0, 0.0]
        };
    }
}

/// Parse an ASCII or binary `.ply` polygon mesh into a validated [`Scene`].
///
/// Supports `format ascii 1.0`, `format binary_little_endian 1.0`, and `format binary_big_endian
/// 1.0`. Reads `element vertex` (`x`, `y`, `z`, optional `nx`/`ny`/`nz`, `s`/`u` & `t`/`v` `UV`s,
/// `red`/`green`/`blue`/`alpha` as `uchar` or `float` converted to linear [`Vertex::color`]) and
/// `element face` (`vertex_indices` or `vertex_index`, fan-triangulated). Smooth vertex normals
/// are auto-computed when absent.
///
/// # Errors
/// Returns an error if the header or payload is malformed, unsupported, truncated, exceeds scene
/// limits, or contains no valid triangles.
pub fn load_ply_mesh(bytes: &[u8]) -> Result<Scene> {
    ensure!(!bytes.is_empty(), "PLY input is empty");
    let header = parse_ply_header(bytes)?;
    let payload = &bytes[header.data_offset..];
    let mut reader = PlyReader::new(header.format, payload)?;

    let mut vertices: Option<Vec<Vertex>> = None;
    let mut indices: Vec<u32> = Vec::new();
    let mut has_normals = false;
    let mut has_alpha = false;

    for elem in &header.elements {
        match elem.name.as_str() {
            "vertex" => {
                let (verts, norms, alpha) = read_ply_vertices(elem, &mut reader)?;
                vertices = Some(verts);
                has_normals = norms;
                has_alpha = alpha;
            }
            "face" => {
                let vcount = vertices
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("PLY face element appeared before vertex"))?
                    .len();
                indices = read_ply_faces(elem, &mut reader, vcount)?;
            }
            _ => {
                for _ in 0..elem.count {
                    for prop in &elem.properties {
                        reader.skip_property(prop)?;
                    }
                }
            }
        }
    }

    let mut vertices =
        vertices.ok_or_else(|| anyhow::anyhow!("PLY file missing 'vertex' element"))?;
    ensure!(!vertices.is_empty(), "PLY mesh contains zero vertices");
    ensure!(
        !indices.is_empty(),
        "PLY mesh contains zero valid triangles"
    );

    fill_missing_smooth_normals(&mut vertices, &indices, has_normals);
    let blend = has_alpha && vertices.iter().any(|v| v.color[3] < 0.999);

    let scene = Scene {
        geometries: vec![Geometry { vertices, indices }],
        materials: vec![Material {
            name: "ply_mesh".to_owned(),
            blend,
            ..Material::default()
        }],
        instances: vec![Instance {
            geometry: 0,
            material: 0,
            transform: Mat4::IDENTITY,
        }],
        ..Scene::default()
    };
    scene.validate()?;
    Ok(scene)
}

/// Dispatch 3D asset decoding by format name (`"obj"`, `"stl"`, or `"ply"`, case-insensitive).
///
/// Leading dots (such as `".obj"`) and surrounding ASCII whitespace are ignored.
///
/// # Errors
/// Returns an error if `format` is unsupported or if the underlying format loader fails.
pub fn load_asset_by_format(bytes: &[u8], format: &str) -> Result<Scene> {
    let norm = format.trim().trim_start_matches('.').to_ascii_lowercase();
    match norm.as_str() {
        "obj" => load_obj(bytes, None),
        "stl" => load_stl(bytes),
        "ply" => load_ply_mesh(bytes),
        _ => bail!("unsupported 3D asset format '{format}' (expected obj, stl, or ply)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_binary_stl(header_prefix: &[u8], tris: &[([f32; 3], [[f32; 3]; 3])]) -> Vec<u8> {
        let mut out = vec![0_u8; 84 + 50 * tris.len()];
        let copy_len = header_prefix.len().min(80);
        out[..copy_len].copy_from_slice(&header_prefix[..copy_len]);
        let count = u32::try_from(tris.len()).expect("tri count fits u32");
        out[80..84].copy_from_slice(&count.to_le_bytes());
        let mut cursor = 84;
        for (normal, verts) in tris {
            for c in normal {
                out[cursor..cursor + 4].copy_from_slice(&c.to_le_bytes());
                cursor += 4;
            }
            for v in verts {
                for c in v {
                    out[cursor..cursor + 4].copy_from_slice(&c.to_le_bytes());
                    cursor += 4;
                }
            }
            cursor += 2; // attribute byte count
        }
        out
    }

    #[test]
    fn load_obj_with_mtl_negative_indices_ngons_and_auto_normals() {
        let mtl = r"
# Test MTL library
newmtl red_glass
Kd 1.0 0.5 0.0
Ke 0.5 0.0 0.0
Ns 100.0
d 0.6

newmtl pbr_metal
Kd 0.8 0.8 0.9
Pm 0.9
Pr 0.15
Ns 500.0
Tr 0.0
";
        let obj = r"
# Pentagon + quad with negative relative indices and mixed face formats
o hero_mesh
usemtl red_glass
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 1.2 0.8 0.0
v 0.5 1.3 0.0
v -0.2 0.8 0.0
vt 0.0 0.0
vt 1.0 0.0
vt 1.0 1.0
vt 0.5 1.0
vt 0.0 1.0
# Negative relative indices on a 5-gon (no vn -> auto smooth normals)
f -5/-5 -4/-4 -3/-3 -2/-2 -1/-1

g top_plate
usemtl pbr_metal
v 0.0 0.0 1.0
v 1.0 0.0 1.0
v 1.0 1.0 1.0
v 0.0 1.0 1.0
vn 0.0 0.0 1.0
# Quad with v//vn format
f 6//1 7//1 8//1 9//1
";
        let scene = load_obj(obj.as_bytes(), Some(mtl.as_bytes())).expect("load obj+mtl");
        scene.validate().expect("valid obj scene");
        assert_eq!(scene.geometries.len(), 2);
        assert_eq!(scene.instances.len(), 2);
        assert_eq!(scene.materials.len(), 2);

        // Pentagon fan-triangulates to 3 triangles (9 indices).
        let g0 = &scene.geometries[0];
        assert_eq!(g0.indices.len(), 9);
        assert_eq!(g0.vertices.len(), 5);
        for v in &g0.vertices {
            let n = Vec3::from_array(v.normal);
            assert!((n.length() - 1.0).abs() < 1e-5);
            assert!(
                (n.z - 1.0).abs() < 1e-5,
                "CCW XY pentagon normal must be +Z"
            );
        }

        // Quad fan-triangulates to 2 triangles (6 indices).
        let g1 = &scene.geometries[1];
        assert_eq!(g1.indices.len(), 6);
        assert_eq!(g1.vertices.len(), 4);

        // Verify MTL conversions: Kd sRGB->linear, Ns->roughness, d->blend, Pm/Pr precedence.
        let m0 = &scene.materials[scene.instances[0].material];
        assert_eq!(m0.name, "red_glass");
        assert!((m0.base_color[0] - 1.0).abs() < 1e-5);
        assert!(
            (m0.base_color[1] - srgb_to_linear(0.5)).abs() < 1e-5,
            "Kd green should convert sRGB->linear"
        );
        assert!((m0.base_color[3] - 0.6).abs() < 1e-5);
        assert!(m0.blend);
        assert!(m0.emissive[0] > 0.2);
        let expected_rough = (2.0_f32 / 102.0).sqrt();
        assert!((m0.roughness - expected_rough).abs() < 1e-5);

        let m1 = &scene.materials[scene.instances[1].material];
        assert_eq!(m1.name, "pbr_metal");
        assert!((m1.metallic - 0.9).abs() < 1e-5);
        assert!(
            (m1.roughness - 0.15).abs() < 1e-5,
            "explicit Pr must override later Ns"
        );
        assert!(!m1.blend);
    }

    #[test]
    fn load_stl_binary_and_ascii_with_welding_and_zero_normal_repair() {
        // Two triangles forming a unit quad in the XY plane with zero stored normals.
        let quad_tris = [
            (
                [0.0, 0.0, 0.0],
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
            ),
            (
                [0.0, 0.0, 0.0],
                [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
            ),
        ];
        // Intentionally start binary header with "solid " to verify length-based detection.
        let bin_bytes = build_binary_stl(b"solid tricky_binary_header", &quad_tris);
        let bin_scene = load_stl(&bin_bytes).expect("load binary stl");
        bin_scene.validate().expect("valid binary stl scene");
        assert_eq!(bin_scene.geometries[0].indices.len(), 6);
        assert_eq!(
            bin_scene.geometries[0].vertices.len(),
            4,
            "shared quad corners must weld from 6 down to 4"
        );
        for v in &bin_scene.geometries[0].vertices {
            let n = Vec3::from_array(v.normal);
            assert!((n - Vec3::Z).length() < 1e-5);
        }

        let ascii_stl = r"
solid unit_quad
  facet normal 0 0 0
    outer loop
      vertex 0.0 0.0 0.0
      vertex 1.0 0.0 0.0
      vertex 1.0 1.0 0.0
    endloop
  endfacet
  facet normal 0 0 1
    outer loop
      vertex 0.0 0.0 0.0
      vertex 1.0 1.0 0.0
      vertex 0.0 1.0 0.0
    endloop
  endfacet
endsolid unit_quad
";
        let ascii_scene = load_stl(ascii_stl.as_bytes()).expect("load ascii stl");
        ascii_scene.validate().expect("valid ascii stl scene");
        assert_eq!(ascii_scene.materials[0].name, "unit_quad");
        assert_eq!(ascii_scene.geometries[0].vertices.len(), 4);
        assert_eq!(ascii_scene.geometries[0].indices.len(), 6);
        for v in &ascii_scene.geometries[0].vertices {
            let n = Vec3::from_array(v.normal);
            assert!((n - Vec3::Z).length() < 1e-5);
        }
    }

    struct PlyBinVert {
        pos: [f32; 3],
        norm: [f32; 3],
        uv: [f32; 2],
        col: [f32; 4],
        tag: u8,
    }

    #[test]
    fn load_ply_mesh_ascii_with_uchar_vertex_colors() {
        let ascii_ply = "\
ply
format ascii 1.0
comment colored quad without normals
element vertex 4
property float x
property float y
property float z
property float s
property float t
property uchar red
property uchar green
property uchar blue
property uchar alpha
element face 1
property list uchar int vertex_indices
end_header
0.0 0.0 0.0 0.0 0.0 255 128 0 255
1.0 0.0 0.0 1.0 0.0 0 255 0 255
1.0 1.0 0.0 1.0 1.0 0 0 255 128
0.0 1.0 0.0 0.0 1.0 255 255 255 255
4 0 1 2 3
";
        let ascii_scene = load_ply_mesh(ascii_ply.as_bytes()).expect("load ascii ply");
        ascii_scene.validate().expect("valid ascii ply scene");
        let g_ascii = &ascii_scene.geometries[0];
        assert_eq!(g_ascii.vertices.len(), 4);
        assert_eq!(g_ascii.indices, vec![0, 1, 2, 0, 2, 3]);
        assert!(
            ascii_scene.materials[0].blend,
            "alpha < 1 should enable blend"
        );
        assert!((g_ascii.vertices[0].color[0] - 1.0).abs() < 1e-5);
        assert!((g_ascii.vertices[0].color[1] - srgb_to_linear(128.0 / 255.0)).abs() < 1e-5);
        assert!((g_ascii.vertices[2].color[3] - 128.0 / 255.0).abs() < 1e-5);
        for v in &g_ascii.vertices {
            let n = Vec3::from_array(v.normal);
            assert!((n - Vec3::Z).length() < 1e-5);
        }
    }

    #[test]
    fn load_ply_mesh_binary_little_endian_with_float_vertex_colors() {
        let mut bin_ply = b"\
ply\n\
format binary_little_endian 1.0\n\
element vertex 3\n\
property float x\n\
property float y\n\
property float z\n\
property float nx\n\
property float ny\n\
property float nz\n\
property float u\n\
property float v\n\
property float red\n\
property float green\n\
property float blue\n\
property float alpha\n\
property uchar custom_tag\n\
element face 1\n\
property list uchar uint vertex_index\n\
end_header\n"
            .to_vec();
        let verts = [
            PlyBinVert {
                pos: [0.0, 0.0, 0.0],
                norm: [0.0, 2.0, 0.0],
                uv: [0.0, 0.0],
                col: [1.0, 0.5, 0.0, 1.0],
                tag: 7,
            },
            PlyBinVert {
                pos: [0.0, 0.0, 1.0],
                norm: [0.0, 2.0, 0.0],
                uv: [0.0, 1.0],
                col: [0.0, 1.0, 0.5, 1.0],
                tag: 8,
            },
            PlyBinVert {
                pos: [1.0, 0.0, 0.0],
                norm: [0.0, 2.0, 0.0],
                uv: [1.0, 0.0],
                col: [0.5, 0.0, 1.0, 1.0],
                tag: 9,
            },
        ];
        for v in verts {
            for f in v.pos.into_iter().chain(v.norm).chain(v.uv).chain(v.col) {
                bin_ply.extend_from_slice(&f.to_le_bytes());
            }
            bin_ply.push(v.tag);
        }
        bin_ply.push(3_u8);
        for idx in [0_u32, 1_u32, 2_u32] {
            bin_ply.extend_from_slice(&idx.to_le_bytes());
        }

        let bin_scene = load_ply_mesh(&bin_ply).expect("load binary ply");
        bin_scene.validate().expect("valid binary ply scene");
        assert!(!bin_scene.materials[0].blend);
        let g_bin = &bin_scene.geometries[0];
        assert_eq!(g_bin.vertices.len(), 3);
        assert_eq!(g_bin.indices, vec![0, 1, 2]);
        assert!((Vec3::from_array(g_bin.vertices[0].normal) - Vec3::Y).length() < 1e-5);
        assert!((g_bin.vertices[0].color[1] - srgb_to_linear(0.5)).abs() < 1e-5);
        assert!((g_bin.vertices[2].uv[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn load_asset_by_format_dispatches_case_insensitively_and_rejects_unknown() {
        let obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
        let stl = b"solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid t\n";
        let ply = b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";

        assert!(load_asset_by_format(obj, "OBJ").is_ok());
        assert!(load_asset_by_format(obj, ".obj").is_ok());
        assert!(load_asset_by_format(stl, " Stl ").is_ok());
        assert!(load_asset_by_format(ply, "PLY").is_ok());
        assert!(load_asset_by_format(obj, "fbx").is_err());

        // Malformed inputs fail cleanly.
        assert!(load_obj(b"v 0 0 0\nf 0 1 2\n", None).is_err());
        assert!(load_obj(b"v 0 0 0\nf 1 2 3\n", None).is_err());
        assert!(load_stl(b"not an stl").is_err());
        assert!(load_ply_mesh(b"ply\nformat ascii 1.0\n").is_err());
    }
}
