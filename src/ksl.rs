//! Komyo Shader Language (`KSL`) pure-Rust node-graph compiler.
//!
//! Validates acyclic typed shader graphs and deterministically compiles them to
//! both `GLSL 300 es` (WebGL 2) and `WGSL` (WebGPU) in under 0.1 ms with zero
//! shader-injection surface and lazy on-demand procedural noise helpers.

use std::collections::{HashMap, VecDeque};
use std::error::Error;
use std::fmt::{self, Write as _};

use serde::{Deserialize, Serialize};

/// Maximum number of nodes permitted in a single KSL graph.
pub const MAX_KSL_NODES: usize = 128;

/// Number of custom float parameter slots (`0..8`, packed into `p0` and `p1`).
pub const MAX_KSL_PARAMS: u8 = 8;

/// Maximum octave count permitted for `Fbm2D`.
pub const MAX_FBM_OCTAVES: u8 = 8;

/// Maximum byte length for a node identifier.
const MAX_NODE_ID_LEN: usize = 64;

/// Built-in KSL preset names accepted by [`preset_graph`].
pub const PRESET_NAMES: &[&str] = &["plasma", "energy_shield", "lava", "retro_crt"];

/// Value type produced by a KSL node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KslType {
    Float,
    Vec2,
    Vec3,
    Vec4,
}

impl KslType {
    /// Number of scalar `f32` lanes in this type.
    #[must_use]
    pub const fn components(self) -> usize {
        match self {
            Self::Float => 1,
            Self::Vec2 => 2,
            Self::Vec3 => 3,
            Self::Vec4 => 4,
        }
    }

    /// Construct a `KslType` from a lane count in `1..=4`.
    #[must_use]
    pub const fn from_components(n: usize) -> Option<Self> {
        match n {
            1 => Some(Self::Float),
            2 => Some(Self::Vec2),
            3 => Some(Self::Vec3),
            4 => Some(Self::Vec4),
            _ => None,
        }
    }

    /// Type spelling in `GLSL 300 es`.
    #[must_use]
    pub const fn glsl_type(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Vec2 => "vec2",
            Self::Vec3 => "vec3",
            Self::Vec4 => "vec4",
        }
    }

    /// Type spelling in `WGSL`.
    #[must_use]
    pub const fn wgsl_type(self) -> &'static str {
        match self {
            Self::Float => "f32",
            Self::Vec2 => "vec2<f32>",
            Self::Vec3 => "vec3<f32>",
            Self::Vec4 => "vec4<f32>",
        }
    }

    /// Returns true if this type is a vector (`Vec2`, `Vec3`, or `Vec4`).
    #[must_use]
    pub const fn is_vector(self) -> bool {
        !matches!(self, Self::Float)
    }
}

impl fmt::Display for KslType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.glsl_type())
    }
}

/// Target pipeline stage of a KSL graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KslKind {
    #[default]
    Material,
    Post,
}

/// Output hook bindings for a KSL graph.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KslOutputs {
    /// Material vertex displacement (`Vec3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vertex_offset: Option<String>,
    /// Material linear base color override (`Vec3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_color: Option<String>,
    /// Material linear emissive override (`Vec3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emissive: Option<String>,
    /// Material roughness override (`Float`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness: Option<String>,
    /// Material metallic override (`Float`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metallic: Option<String>,
    /// Material opacity override (`Float`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<String>,
    /// Material discard signal (`Float`, `< 0.0` discards fragment).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discard_if: Option<String>,
    /// Post-process output linear RGB color (`Vec3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
}

/// A single named node in a KSL DAG.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KslNode {
    pub id: String,
    pub op: KslOp,
}

/// Node operations supported by the KSL compiler.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum KslOp {
    // Inputs
    WorldPos,
    LocalPos,
    Normal,
    ViewDir,
    Uv,
    VertexColor,
    Time,
    Param {
        index: u8,
    },
    SceneColor,
    ScreenUv,
    Depth,

    // Literals
    Float {
        value: f32,
    },
    Vec2 {
        value: [f32; 2],
    },
    Vec3 {
        value: [f32; 3],
    },
    Vec4 {
        value: [f32; 4],
    },

    // Unary
    Abs {
        a: String,
    },
    Floor {
        a: String,
    },
    Fract {
        a: String,
    },
    Sin {
        a: String,
    },
    Cos {
        a: String,
    },
    Sqrt {
        a: String,
    },
    Exp {
        a: String,
    },
    Neg {
        a: String,
    },
    OneMinus {
        a: String,
    },
    Normalize {
        a: String,
    },
    Length {
        a: String,
    },

    // Binary
    Add {
        a: String,
        b: String,
    },
    Sub {
        a: String,
        b: String,
    },
    Mul {
        a: String,
        b: String,
    },
    Div {
        a: String,
        b: String,
    },
    Pow {
        a: String,
        b: String,
    },
    Mod {
        a: String,
        b: String,
    },
    Min {
        a: String,
        b: String,
    },
    Max {
        a: String,
        b: String,
    },
    Step {
        a: String,
        b: String,
    },
    Dot {
        a: String,
        b: String,
    },
    Cross {
        a: String,
        b: String,
    },
    Reflect {
        a: String,
        b: String,
    },

    // Ternary
    Clamp {
        a: String,
        b: String,
        c: String,
    },
    Mix {
        a: String,
        b: String,
        c: String,
    },
    Smoothstep {
        a: String,
        b: String,
        c: String,
    },

    // Fresnel (uses Normal & ViewDir -> Float)
    Fresnel {
        #[serde(default)]
        power: Option<String>,
    },

    // Vector constructors & swizzle
    MakeVec2 {
        x: String,
        y: String,
    },
    MakeVec3 {
        x: String,
        y: String,
        z: String,
    },
    MakeVec4 {
        x: String,
        y: String,
        z: String,
        w: String,
    },
    Swizzle {
        a: String,
        mask: String,
    },

    // Procedural noise (inline built-in helpers emitted only when used)
    #[serde(rename = "noise2d", alias = "noise_2d", alias = "noise2_d")]
    Noise2D {
        p: String,
    },
    #[serde(rename = "noise3d", alias = "noise_3d", alias = "noise3_d")]
    Noise3D {
        p: String,
    },
    #[serde(rename = "fbm2d", alias = "fbm_2d", alias = "fbm2_d")]
    Fbm2D {
        p: String,
        #[serde(default)]
        octaves: Option<u8>,
    },
    #[serde(rename = "voronoi2d", alias = "voronoi_2d", alias = "voronoi2_d")]
    Voronoi2D {
        p: String,
    },
    Checker {
        p: String,
        #[serde(default)]
        scale: Option<String>,
    },
}

/// Declarative KSL shader node graph.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KslGraph {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub kind: KslKind,
    #[serde(default)]
    pub nodes: Vec<KslNode>,
    #[serde(default)]
    pub outputs: KslOutputs,
}

/// Structured compilation or validation error returned by the KSL compiler.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KslError {
    pub code: String,
    pub node_id: Option<String>,
    pub message: String,
    pub hint: String,
}

impl KslError {
    fn new(
        code: &'static str,
        node_id: Option<&str>,
        message: impl Into<String>,
        hint: impl Into<String>,
    ) -> Self {
        Self {
            code: String::from(code),
            node_id: node_id.map(String::from),
            message: message.into(),
            hint: hint.into(),
        }
    }
}

impl fmt::Display for KslError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(id) = &self.node_id {
            write!(
                f,
                "[{}] node '{}': {} (hint: {})",
                self.code, id, self.message, self.hint
            )
        } else {
            write!(f, "[{}] {} (hint: {})", self.code, self.message, self.hint)
        }
    }
}

impl Error for KslError {}

/// Validated metadata and topological schedule for a [`KslGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KslValidated {
    pub kind: KslKind,
    pub topo_order: Vec<usize>,
    pub node_types: Vec<KslType>,
    pub vertex_nodes: Vec<usize>,
    pub fragment_nodes: Vec<usize>,
    pub post_nodes: Vec<usize>,
    pub has_vertex_offset: bool,
    output_indices: ResolvedOutputs,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ResolvedOutputs {
    vertex_offset: Option<usize>,
    base_color: Option<usize>,
    emissive: Option<usize>,
    roughness: Option<usize>,
    metallic: Option<usize>,
    alpha: Option<usize>,
    discard_if: Option<usize>,
    color: Option<usize>,
}

impl KslValidated {
    /// Returns the inferred [`KslType`] for a node by original index.
    #[must_use]
    pub fn node_type(&self, index: usize) -> Option<KslType> {
        self.node_types.get(index).copied()
    }

    /// Returns the total number of validated nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.node_types.len()
    }
}

/// Compiled `GLSL 300 es` and `WGSL` shader snippets for a material graph.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledKslMaterial {
    pub hash: u64,
    pub has_vertex_offset: bool,
    pub glsl_vertex_fn: String,
    pub glsl_fragment_fn: String,
    pub wgsl_vertex_fn: String,
    pub wgsl_fragment_fn: String,
}

/// Compiled `GLSL 300 es` and `WGSL` shader snippets for a post-process graph.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledKslPost {
    pub hash: u64,
    pub glsl_post_fn: String,
    pub wgsl_post_fn: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetLang {
    Glsl,
    Wgsl,
}

#[derive(Clone, Copy, Debug, Default)]
struct HelperFlags(u16);

impl HelperFlags {
    const HASH21: u16 = 1 << 0;
    const HASH22: u16 = 1 << 1;
    const HASH31: u16 = 1 << 2;
    const NOISE2D: u16 = 1 << 3;
    const NOISE3D: u16 = 1 << 4;
    const FBM2D: u16 = 1 << 5;
    const VORONOI2D: u16 = 1 << 6;
    const CHECKER2D: u16 = 1 << 7;
    const CHECKER3D: u16 = 1 << 8;

    const fn set(&mut self, bits: u16) {
        self.0 |= bits;
    }

    const fn has(self, bit: u16) -> bool {
        (self.0 & bit) != 0
    }
}

impl KslGraph {
    /// Parse a KSL graph from JSON text.
    ///
    /// # Errors
    /// Returns [`KslError`] with code `KSL_JSON_PARSE` if JSON deserialization fails.
    pub fn from_json(json: &str) -> Result<Self, KslError> {
        serde_json::from_str(json).map_err(|err| {
            KslError::new(
                "KSL_JSON_PARSE",
                None,
                format!("failed to parse KSL JSON: {err}"),
                "verify graph fields (name, kind, nodes, outputs) and node op type tags",
            )
        })
    }

    /// Serialize this KSL graph to compact JSON.
    ///
    /// # Errors
    /// Returns [`KslError`] with code `KSL_JSON_SERIALIZE` if serialization fails.
    pub fn to_json(&self) -> Result<String, KslError> {
        serde_json::to_string(self).map_err(|err| {
            KslError::new(
                "KSL_JSON_SERIALIZE",
                None,
                format!("failed to serialize KSL graph: {err}"),
                "ensure all node literal values are finite numbers",
            )
        })
    }

    /// Validate node identifiers, DAG acyclicity, stage rules, and expression types.
    ///
    /// # Errors
    /// Returns a structured [`KslError`] describing the first validation violation.
    pub fn validate(&self) -> Result<KslValidated, KslError> {
        let count = self.nodes.len();
        if count > MAX_KSL_NODES {
            return Err(KslError::new(
                "KSL_TOO_MANY_NODES",
                None,
                format!("graph has {count} nodes, exceeding maximum of {MAX_KSL_NODES}"),
                "simplify the graph or fold constant subexpressions to <= 128 nodes",
            ));
        }

        let id_map = self.index_and_validate_ids()?;
        self.validate_node_basics(&id_map)?;
        let topo_order = self.topological_sort(&id_map)?;
        let node_types = self.infer_types(&id_map, &topo_order)?;
        let output_indices = self.validate_outputs(&id_map, &node_types)?;

        let mut vertex_nodes = Vec::new();
        let mut fragment_nodes = Vec::new();
        let mut post_nodes = Vec::new();

        match self.kind {
            KslKind::Material => {
                if let Some(v_root) = output_indices.vertex_offset {
                    vertex_nodes = self.collect_reachable(&[v_root], &id_map, &topo_order);
                    for &idx in &vertex_nodes {
                        if matches!(self.nodes[idx].op, KslOp::ViewDir | KslOp::Fresnel { .. }) {
                            return Err(KslError::new(
                                "KSL_STAGE_MISMATCH",
                                Some(&self.nodes[idx].id),
                                "view_dir and fresnel cannot feed vertex_offset",
                                "use view_dir or fresnel only in fragment outputs (base_color, emissive, roughness, metallic, alpha, discard_if)",
                            ));
                        }
                    }
                }
                let frag_roots: Vec<usize> = [
                    output_indices.base_color,
                    output_indices.emissive,
                    output_indices.roughness,
                    output_indices.metallic,
                    output_indices.alpha,
                    output_indices.discard_if,
                ]
                .into_iter()
                .flatten()
                .collect();
                if !frag_roots.is_empty() {
                    fragment_nodes = self.collect_reachable(&frag_roots, &id_map, &topo_order);
                }
            }
            KslKind::Post => {
                if let Some(c_root) = output_indices.color {
                    post_nodes = self.collect_reachable(&[c_root], &id_map, &topo_order);
                }
            }
        }

        Ok(KslValidated {
            kind: self.kind,
            topo_order,
            node_types,
            vertex_nodes,
            fragment_nodes,
            post_nodes,
            has_vertex_offset: output_indices.vertex_offset.is_some(),
            output_indices,
        })
    }

    /// Validate and compile a `Material` graph to both `GLSL 300 es` and `WGSL`.
    ///
    /// # Errors
    /// Returns [`KslError`] if `self.kind != KslKind::Material` or validation fails.
    pub fn compile_material(&self) -> Result<CompiledKslMaterial, KslError> {
        if self.kind != KslKind::Material {
            return Err(KslError::new(
                "KSL_WRONG_KIND",
                None,
                "compile_material requires a graph with kind 'material'",
                "set kind to 'material' or call compile_post for post-process graphs",
            ));
        }
        let validated = self.validate()?;
        let id_map = self.build_id_map();
        let glsl_vertex_fn = self.emit_material_vertex(TargetLang::Glsl, &validated, &id_map);
        let glsl_fragment_fn = self.emit_material_fragment(TargetLang::Glsl, &validated, &id_map);
        let wgsl_vertex_fn = self.emit_material_vertex(TargetLang::Wgsl, &validated, &id_map);
        let wgsl_fragment_fn = self.emit_material_fragment(TargetLang::Wgsl, &validated, &id_map);

        let hash = fnv1a_64_parts(&[
            b"mat:",
            &[u8::from(validated.has_vertex_offset)],
            glsl_vertex_fn.as_bytes(),
            b"\0",
            glsl_fragment_fn.as_bytes(),
            b"\0",
            wgsl_vertex_fn.as_bytes(),
            b"\0",
            wgsl_fragment_fn.as_bytes(),
        ]);

        Ok(CompiledKslMaterial {
            hash,
            has_vertex_offset: validated.has_vertex_offset,
            glsl_vertex_fn,
            glsl_fragment_fn,
            wgsl_vertex_fn,
            wgsl_fragment_fn,
        })
    }

    /// Validate and compile a `Post` graph to both `GLSL 300 es` and `WGSL`.
    ///
    /// # Errors
    /// Returns [`KslError`] if `self.kind != KslKind::Post` or validation fails.
    pub fn compile_post(&self) -> Result<CompiledKslPost, KslError> {
        if self.kind != KslKind::Post {
            return Err(KslError::new(
                "KSL_WRONG_KIND",
                None,
                "compile_post requires a graph with kind 'post'",
                "set kind to 'post' or call compile_material for material graphs",
            ));
        }
        let validated = self.validate()?;
        let id_map = self.build_id_map();
        let glsl_post_fn = self.emit_post(TargetLang::Glsl, &validated, &id_map);
        let wgsl_post_fn = self.emit_post(TargetLang::Wgsl, &validated, &id_map);

        let hash = fnv1a_64_parts(&[
            b"post:",
            glsl_post_fn.as_bytes(),
            b"\0",
            wgsl_post_fn.as_bytes(),
        ]);

        Ok(CompiledKslPost {
            hash,
            glsl_post_fn,
            wgsl_post_fn,
        })
    }

    fn build_id_map(&self) -> HashMap<&str, usize> {
        let mut map = HashMap::with_capacity(self.nodes.len());
        for (idx, node) in self.nodes.iter().enumerate() {
            map.insert(node.id.as_str(), idx);
        }
        map
    }

    fn index_and_validate_ids(&self) -> Result<HashMap<&str, usize>, KslError> {
        let mut id_map = HashMap::with_capacity(self.nodes.len());
        for (idx, node) in self.nodes.iter().enumerate() {
            if !is_valid_node_id(&node.id) {
                return Err(KslError::new(
                    "KSL_INVALID_ID",
                    Some(&node.id),
                    format!("invalid node identifier '{}'", node.id),
                    "use non-empty ASCII identifiers matching [A-Za-z_][A-Za-z0-9_]{0,63}",
                ));
            }
            if id_map.insert(node.id.as_str(), idx).is_some() {
                return Err(KslError::new(
                    "KSL_DUPLICATE_NODE",
                    Some(&node.id),
                    format!("duplicate node identifier '{}'", node.id),
                    "assign every node in the graph a unique id",
                ));
            }
        }
        Ok(id_map)
    }

    fn validate_node_basics(&self, id_map: &HashMap<&str, usize>) -> Result<(), KslError> {
        for node in &self.nodes {
            validate_op_kind(self.kind, &node.id, &node.op)?;
            validate_op_params(&node.id, &node.op)?;
            for dep in op_deps(&node.op) {
                if !id_map.contains_key(dep) {
                    return Err(KslError::new(
                        "KSL_UNKNOWN_NODE",
                        Some(&node.id),
                        format!("references unknown input node '{dep}'"),
                        "define the referenced node in graph.nodes before connecting it",
                    ));
                }
            }
        }
        Ok(())
    }

    fn topological_sort(&self, id_map: &HashMap<&str, usize>) -> Result<Vec<usize>, KslError> {
        let n = self.nodes.len();
        let mut indegree = vec![0usize; n];
        let mut dependents = vec![Vec::<usize>::new(); n];

        for (idx, node) in self.nodes.iter().enumerate() {
            for dep in op_deps(&node.op) {
                let dep_idx = id_map[dep];
                dependents[dep_idx].push(idx);
                indegree[idx] += 1;
            }
        }

        let mut queue = VecDeque::with_capacity(n);
        for (idx, &deg) in indegree.iter().enumerate() {
            if deg == 0 {
                queue.push_back(idx);
            }
        }

        let mut order = Vec::with_capacity(n);
        while let Some(u) = queue.pop_front() {
            order.push(u);
            for &v in &dependents[u] {
                indegree[v] -= 1;
                if indegree[v] == 0 {
                    queue.push_back(v);
                }
            }
        }

        if order.len() < n {
            let cycle_idx = indegree.iter().position(|&deg| deg > 0).unwrap_or(0);
            let cycle_id = self.nodes[cycle_idx].id.as_str();
            return Err(KslError::new(
                "KSL_CYCLE",
                Some(cycle_id),
                format!("cyclic dependency detected involving node '{cycle_id}'"),
                "remove circular node references so the graph forms a DAG",
            ));
        }

        Ok(order)
    }

    fn infer_types(
        &self,
        id_map: &HashMap<&str, usize>,
        topo_order: &[usize],
    ) -> Result<Vec<KslType>, KslError> {
        let mut types = vec![KslType::Float; self.nodes.len()];
        for &idx in topo_order {
            let node = &self.nodes[idx];
            types[idx] = infer_op_type(&node.id, &node.op, id_map, &types)?;
        }
        Ok(types)
    }

    fn validate_outputs(
        &self,
        id_map: &HashMap<&str, usize>,
        node_types: &[KslType],
    ) -> Result<ResolvedOutputs, KslError> {
        let out = &self.outputs;
        match self.kind {
            KslKind::Material => {
                if out.color.is_some() {
                    return Err(KslError::new(
                        "KSL_OUTPUT_KIND_MISMATCH",
                        out.color.as_deref(),
                        "output 'color' is only valid for post graphs",
                        "use base_color or emissive on material graphs",
                    ));
                }
            }
            KslKind::Post => {
                for (field, val) in [
                    ("vertex_offset", &out.vertex_offset),
                    ("base_color", &out.base_color),
                    ("emissive", &out.emissive),
                    ("roughness", &out.roughness),
                    ("metallic", &out.metallic),
                    ("alpha", &out.alpha),
                    ("discard_if", &out.discard_if),
                ] {
                    if val.is_some() {
                        return Err(KslError::new(
                            "KSL_OUTPUT_KIND_MISMATCH",
                            val.as_deref(),
                            format!("output '{field}' is only valid for material graphs"),
                            "use outputs.color on post graphs",
                        ));
                    }
                }
            }
        }

        let hook = |name, target: Option<&str>, expected| {
            resolve_output_hook(name, target, expected, id_map, node_types)
        };
        Ok(ResolvedOutputs {
            vertex_offset: hook("vertex_offset", out.vertex_offset.as_deref(), KslType::Vec3)?,
            base_color: hook("base_color", out.base_color.as_deref(), KslType::Vec3)?,
            emissive: hook("emissive", out.emissive.as_deref(), KslType::Vec3)?,
            roughness: hook("roughness", out.roughness.as_deref(), KslType::Float)?,
            metallic: hook("metallic", out.metallic.as_deref(), KslType::Float)?,
            alpha: hook("alpha", out.alpha.as_deref(), KslType::Float)?,
            discard_if: hook("discard_if", out.discard_if.as_deref(), KslType::Float)?,
            color: hook("color", out.color.as_deref(), KslType::Vec3)?,
        })
    }

    fn collect_reachable(
        &self,
        roots: &[usize],
        id_map: &HashMap<&str, usize>,
        topo_order: &[usize],
    ) -> Vec<usize> {
        let mut needed = vec![false; self.nodes.len()];
        let mut stack: Vec<usize> = roots.to_vec();
        while let Some(idx) = stack.pop() {
            if needed[idx] {
                continue;
            }
            needed[idx] = true;
            for dep in op_deps(&self.nodes[idx].op) {
                let dep_idx = id_map[dep];
                if !needed[dep_idx] {
                    stack.push(dep_idx);
                }
            }
        }
        topo_order
            .iter()
            .copied()
            .filter(|&idx| needed[idx])
            .collect()
    }

    fn scan_helpers(
        &self,
        nodes: &[usize],
        types: &[KslType],
        id_map: &HashMap<&str, usize>,
    ) -> HelperFlags {
        let mut flags = HelperFlags::default();
        for &idx in nodes {
            match &self.nodes[idx].op {
                KslOp::Noise2D { .. } => flags.set(HelperFlags::HASH21 | HelperFlags::NOISE2D),
                KslOp::Noise3D { .. } => flags.set(HelperFlags::HASH31 | HelperFlags::NOISE3D),
                KslOp::Fbm2D { .. } => {
                    flags.set(HelperFlags::HASH21 | HelperFlags::NOISE2D | HelperFlags::FBM2D);
                }
                KslOp::Voronoi2D { .. } => {
                    flags.set(HelperFlags::HASH22 | HelperFlags::VORONOI2D);
                }
                KslOp::Checker { p, .. } => {
                    let p_ty = types[id_map[p.as_str()]];
                    if p_ty == KslType::Vec3 {
                        flags.set(HelperFlags::CHECKER3D);
                    } else {
                        flags.set(HelperFlags::CHECKER2D);
                    }
                }
                _ => {}
            }
        }
        flags
    }

    fn emit_material_vertex(
        &self,
        lang: TargetLang,
        validated: &KslValidated,
        id_map: &HashMap<&str, usize>,
    ) -> String {
        let mut out = String::with_capacity(512);
        // Use a dedicated `ksl_vh_` prefix so WGSL vertex and fragment helpers can
        // coexist inside the same WGSL shader module with zero symbol collisions.
        let pfx = "ksl_vh_";
        let Some(root) = validated.output_indices.vertex_offset else {
            match lang {
                TargetLang::Glsl => {
                    out.push_str(
                        "vec3 ksl_vertex_offset(vec3 local_pos, vec3 world_pos, vec3 normal, vec2 uv, vec4 vert_color, float time, vec4 p0, vec4 p1) {\n    return vec3(0.0);\n}\n",
                    );
                }
                TargetLang::Wgsl => {
                    out.push_str(
                        "fn ksl_vertex_offset(local_pos: vec3<f32>, world_pos: vec3<f32>, normal: vec3<f32>, uv: vec2<f32>, vert_color: vec4<f32>, time: f32, p0: vec4<f32>, p1: vec4<f32>) -> vec3<f32> {\n    return vec3<f32>(0.0);\n}\n",
                    );
                }
            }
            return out;
        };

        let helpers = self.scan_helpers(&validated.vertex_nodes, &validated.node_types, id_map);
        emit_helpers(&mut out, lang, pfx, helpers);

        match lang {
            TargetLang::Glsl => {
                out.push_str(
                    "vec3 ksl_vertex_offset(vec3 local_pos, vec3 world_pos, vec3 normal, vec2 uv, vec4 vert_color, float time, vec4 p0, vec4 p1) {\n",
                );
            }
            TargetLang::Wgsl => {
                out.push_str(
                    "fn ksl_vertex_offset(local_pos: vec3<f32>, world_pos: vec3<f32>, normal: vec3<f32>, uv: vec2<f32>, vert_color: vec4<f32>, time: f32, p0: vec4<f32>, p1: vec4<f32>) -> vec3<f32> {\n",
                );
            }
        }

        let var_map = emit_node_statements(
            &mut out,
            lang,
            pfx,
            &self.nodes,
            &validated.vertex_nodes,
            &validated.node_types,
            id_map,
        );
        let root_slot = var_map[root];
        let _ = writeln!(out, "    return ksl_v{root_slot};");
        out.push_str("}\n");
        out
    }

    fn emit_material_fragment(
        &self,
        lang: TargetLang,
        validated: &KslValidated,
        id_map: &HashMap<&str, usize>,
    ) -> String {
        let mut out = String::with_capacity(1024);
        let pfx = "ksl_h_";
        let helpers = self.scan_helpers(&validated.fragment_nodes, &validated.node_types, id_map);
        emit_helpers(&mut out, lang, pfx, helpers);

        match lang {
            TargetLang::Glsl => {
                out.push_str(
                    "void ksl_eval_surface(vec3 local_pos, vec3 world_pos, vec3 normal, vec3 view_dir, vec2 uv, vec4 vert_color, float time, vec4 p0, vec4 p1, inout vec3 base_color, inout vec3 emissive, inout float roughness, inout float metallic, inout float alpha, out bool should_discard) {\n    should_discard = false;\n",
                );
            }
            TargetLang::Wgsl => {
                out.push_str(
                    "struct KslSurface {\n    base_color: vec3<f32>,\n    emissive: vec3<f32>,\n    roughness: f32,\n    metallic: f32,\n    alpha: f32,\n    discard_frag: bool,\n}\n\nfn ksl_eval_surface(local_pos: vec3<f32>, world_pos: vec3<f32>, normal: vec3<f32>, view_dir: vec3<f32>, uv: vec2<f32>, vert_color: vec4<f32>, time: f32, p0: vec4<f32>, p1: vec4<f32>, in_base: vec3<f32>, in_emissive: vec3<f32>, in_roughness: f32, in_metallic: f32, in_alpha: f32) -> KslSurface {\n    var ksl_out = KslSurface(in_base, in_emissive, in_roughness, in_metallic, in_alpha, false);\n",
                );
            }
        }

        let var_map = emit_node_statements(
            &mut out,
            lang,
            pfx,
            &self.nodes,
            &validated.fragment_nodes,
            &validated.node_types,
            id_map,
        );

        emit_material_epilogue(&mut out, lang, validated.output_indices, &var_map);
        out.push_str("}\n");
        out
    }

    fn emit_post(
        &self,
        lang: TargetLang,
        validated: &KslValidated,
        id_map: &HashMap<&str, usize>,
    ) -> String {
        let mut out = String::with_capacity(1024);
        let pfx = "ksl_h_";
        let Some(root) = validated.output_indices.color else {
            match lang {
                TargetLang::Glsl => {
                    out.push_str(
                        "vec3 ksl_eval_post(vec3 scene_color, vec2 screen_uv, float depth, float time, vec4 p0, vec4 p1) {\n    return scene_color;\n}\n",
                    );
                }
                TargetLang::Wgsl => {
                    out.push_str(
                        "fn ksl_eval_post(scene_color: vec3<f32>, screen_uv: vec2<f32>, depth: f32, time: f32, p0: vec4<f32>, p1: vec4<f32>) -> vec3<f32> {\n    return scene_color;\n}\n",
                    );
                }
            }
            return out;
        };

        let helpers = self.scan_helpers(&validated.post_nodes, &validated.node_types, id_map);
        emit_helpers(&mut out, lang, pfx, helpers);

        match lang {
            TargetLang::Glsl => {
                out.push_str(
                    "vec3 ksl_eval_post(vec3 scene_color, vec2 screen_uv, float depth, float time, vec4 p0, vec4 p1) {\n",
                );
            }
            TargetLang::Wgsl => {
                out.push_str(
                    "fn ksl_eval_post(scene_color: vec3<f32>, screen_uv: vec2<f32>, depth: f32, time: f32, p0: vec4<f32>, p1: vec4<f32>) -> vec3<f32> {\n",
                );
            }
        }

        let var_map = emit_node_statements(
            &mut out,
            lang,
            pfx,
            &self.nodes,
            &validated.post_nodes,
            &validated.node_types,
            id_map,
        );
        let root_slot = var_map[root];
        match lang {
            TargetLang::Glsl => {
                let _ = writeln!(out, "    return max(ksl_v{root_slot}, vec3(0.0));");
            }
            TargetLang::Wgsl => {
                let _ = writeln!(out, "    return max(ksl_v{root_slot}, vec3<f32>(0.0));");
            }
        }
        out.push_str("}\n");
        out
    }
}

fn emit_material_epilogue(
    out: &mut String,
    lang: TargetLang,
    ro: ResolvedOutputs,
    var_map: &[usize],
) {
    match lang {
        TargetLang::Glsl => {
            if let Some(idx) = ro.base_color {
                let _ = writeln!(
                    out,
                    "    base_color = max(ksl_v{}, vec3(0.0));",
                    var_map[idx]
                );
            }
            if let Some(idx) = ro.emissive {
                let _ = writeln!(out, "    emissive = max(ksl_v{}, vec3(0.0));", var_map[idx]);
            }
            if let Some(idx) = ro.roughness {
                let _ = writeln!(
                    out,
                    "    roughness = clamp(ksl_v{}, 0.0, 1.0);",
                    var_map[idx]
                );
            }
            if let Some(idx) = ro.metallic {
                let _ = writeln!(
                    out,
                    "    metallic = clamp(ksl_v{}, 0.0, 1.0);",
                    var_map[idx]
                );
            }
            if let Some(idx) = ro.alpha {
                let _ = writeln!(out, "    alpha = clamp(ksl_v{}, 0.0, 1.0);", var_map[idx]);
            }
            if let Some(idx) = ro.discard_if {
                let _ = writeln!(out, "    should_discard = (ksl_v{} < 0.0);", var_map[idx]);
            }
        }
        TargetLang::Wgsl => {
            if let Some(idx) = ro.base_color {
                let _ = writeln!(
                    out,
                    "    ksl_out.base_color = max(ksl_v{}, vec3<f32>(0.0));",
                    var_map[idx]
                );
            }
            if let Some(idx) = ro.emissive {
                let _ = writeln!(
                    out,
                    "    ksl_out.emissive = max(ksl_v{}, vec3<f32>(0.0));",
                    var_map[idx]
                );
            }
            if let Some(idx) = ro.roughness {
                let _ = writeln!(
                    out,
                    "    ksl_out.roughness = clamp(ksl_v{}, 0.0, 1.0);",
                    var_map[idx]
                );
            }
            if let Some(idx) = ro.metallic {
                let _ = writeln!(
                    out,
                    "    ksl_out.metallic = clamp(ksl_v{}, 0.0, 1.0);",
                    var_map[idx]
                );
            }
            if let Some(idx) = ro.alpha {
                let _ = writeln!(
                    out,
                    "    ksl_out.alpha = clamp(ksl_v{}, 0.0, 1.0);",
                    var_map[idx]
                );
            }
            if let Some(idx) = ro.discard_if {
                let _ = writeln!(
                    out,
                    "    ksl_out.discard_frag = (ksl_v{} < 0.0);",
                    var_map[idx]
                );
            }
            out.push_str("    return ksl_out;\n");
        }
    }
}

fn is_valid_node_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_NODE_ID_LEN {
        return false;
    }
    let first = bytes[0];
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
}

fn op_deps(op: &KslOp) -> Vec<&str> {
    match op {
        KslOp::WorldPos
        | KslOp::LocalPos
        | KslOp::Normal
        | KslOp::ViewDir
        | KslOp::Uv
        | KslOp::VertexColor
        | KslOp::Time
        | KslOp::Param { .. }
        | KslOp::SceneColor
        | KslOp::ScreenUv
        | KslOp::Depth
        | KslOp::Float { .. }
        | KslOp::Vec2 { .. }
        | KslOp::Vec3 { .. }
        | KslOp::Vec4 { .. } => Vec::new(),

        KslOp::Abs { a }
        | KslOp::Floor { a }
        | KslOp::Fract { a }
        | KslOp::Sin { a }
        | KslOp::Cos { a }
        | KslOp::Sqrt { a }
        | KslOp::Exp { a }
        | KslOp::Neg { a }
        | KslOp::OneMinus { a }
        | KslOp::Normalize { a }
        | KslOp::Length { a }
        | KslOp::Swizzle { a, .. } => vec![a.as_str()],

        KslOp::Add { a, b }
        | KslOp::Sub { a, b }
        | KslOp::Mul { a, b }
        | KslOp::Div { a, b }
        | KslOp::Pow { a, b }
        | KslOp::Mod { a, b }
        | KslOp::Min { a, b }
        | KslOp::Max { a, b }
        | KslOp::Step { a, b }
        | KslOp::Dot { a, b }
        | KslOp::Cross { a, b }
        | KslOp::Reflect { a, b } => vec![a.as_str(), b.as_str()],

        KslOp::Clamp { a, b, c } | KslOp::Mix { a, b, c } | KslOp::Smoothstep { a, b, c } => {
            vec![a.as_str(), b.as_str(), c.as_str()]
        }

        KslOp::Fresnel { power } => power.as_deref().into_iter().collect(),

        KslOp::MakeVec2 { x, y } => vec![x.as_str(), y.as_str()],
        KslOp::MakeVec3 { x, y, z } => vec![x.as_str(), y.as_str(), z.as_str()],
        KslOp::MakeVec4 { x, y, z, w } => vec![x.as_str(), y.as_str(), z.as_str(), w.as_str()],

        KslOp::Noise2D { p }
        | KslOp::Noise3D { p }
        | KslOp::Fbm2D { p, .. }
        | KslOp::Voronoi2D { p } => vec![p.as_str()],
        KslOp::Checker { p, scale } => {
            let mut v = vec![p.as_str()];
            if let Some(s) = scale.as_deref() {
                v.push(s);
            }
            v
        }
    }
}

fn validate_op_kind(kind: KslKind, node_id: &str, op: &KslOp) -> Result<(), KslError> {
    match kind {
        KslKind::Material => {
            if matches!(op, KslOp::SceneColor | KslOp::ScreenUv | KslOp::Depth) {
                return Err(KslError::new(
                    "KSL_KIND_MISMATCH",
                    Some(node_id),
                    "post-process input used in a material graph",
                    "use scene_color, screen_uv, and depth only when kind is 'post'",
                ));
            }
        }
        KslKind::Post => {
            if matches!(
                op,
                KslOp::WorldPos
                    | KslOp::LocalPos
                    | KslOp::Normal
                    | KslOp::ViewDir
                    | KslOp::Uv
                    | KslOp::VertexColor
                    | KslOp::Fresnel { .. }
            ) {
                return Err(KslError::new(
                    "KSL_KIND_MISMATCH",
                    Some(node_id),
                    "material input used in a post-process graph",
                    "use scene_color, screen_uv, depth, time, or param in post graphs",
                ));
            }
        }
    }
    Ok(())
}

fn validate_op_params(node_id: &str, op: &KslOp) -> Result<(), KslError> {
    match op {
        KslOp::Param { index } if *index >= MAX_KSL_PARAMS => {
            return Err(KslError::new(
                "KSL_PARAM_RANGE",
                Some(node_id),
                format!("param index {index} out of bounds (must be 0..{MAX_KSL_PARAMS})"),
                "use a parameter index from 0 through 7",
            ));
        }
        KslOp::Float { value } if !value.is_finite() => {
            return Err(non_finite_error(node_id));
        }
        KslOp::Vec2 { value } if !value.iter().all(|v| v.is_finite()) => {
            return Err(non_finite_error(node_id));
        }
        KslOp::Vec3 { value } if !value.iter().all(|v| v.is_finite()) => {
            return Err(non_finite_error(node_id));
        }
        KslOp::Vec4 { value } if !value.iter().all(|v| v.is_finite()) => {
            return Err(non_finite_error(node_id));
        }
        KslOp::Fbm2D { octaves, .. } => {
            let oct = octaves.unwrap_or(4);
            if oct == 0 || oct > MAX_FBM_OCTAVES {
                return Err(KslError::new(
                    "KSL_INVALID_OCTAVES",
                    Some(node_id),
                    format!("fbm2d octaves {oct} out of range 1..={MAX_FBM_OCTAVES}"),
                    "choose an octave count between 1 and 8",
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

fn non_finite_error(node_id: &str) -> KslError {
    KslError::new(
        "KSL_NON_FINITE",
        Some(node_id),
        "literal contains NaN or infinity",
        "replace non-finite literal values with finite f32 numbers",
    )
}

fn broadcast_binary(a: KslType, b: KslType) -> Option<KslType> {
    if a == b {
        Some(a)
    } else if a == KslType::Float {
        Some(b)
    } else if b == KslType::Float {
        Some(a)
    } else {
        None
    }
}

fn broadcast_ternary(a: KslType, b: KslType, c: KslType) -> Option<KslType> {
    broadcast_binary(broadcast_binary(a, b)?, c)
}

fn parse_swizzle(node_id: &str, input_ty: KslType, mask: &str) -> Result<String, KslError> {
    if mask.is_empty() || mask.len() > 4 {
        return Err(KslError::new(
            "KSL_INVALID_SWIZZLE",
            Some(node_id),
            format!("swizzle mask '{mask}' must have length 1..=4"),
            "use 1 to 4 channel letters from xyzw, rgba, or stpq",
        ));
    }

    let mut set_kind: Option<u8> = None;
    let mut canonical = String::with_capacity(mask.len());
    let max_lanes = input_ty.components();

    for ch in mask.chars() {
        let (set_id, lane, canon_ch) = match ch {
            'x' => (0u8, 0usize, 'x'),
            'y' => (0, 1, 'y'),
            'z' => (0, 2, 'z'),
            'w' => (0, 3, 'w'),
            'r' => (1, 0, 'x'),
            'g' => (1, 1, 'y'),
            'b' => (1, 2, 'z'),
            'a' => (1, 3, 'w'),
            's' => (2, 0, 'x'),
            't' => (2, 1, 'y'),
            'p' => (2, 2, 'z'),
            'q' => (2, 3, 'w'),
            _ => {
                return Err(KslError::new(
                    "KSL_INVALID_SWIZZLE",
                    Some(node_id),
                    format!("swizzle mask '{mask}' contains invalid character '{ch}'"),
                    "use only letters from xyzw, rgba, or stpq",
                ));
            }
        };

        if let Some(prev) = set_kind {
            if prev != set_id {
                return Err(KslError::new(
                    "KSL_INVALID_SWIZZLE",
                    Some(node_id),
                    format!("swizzle mask '{mask}' mixes channel families (xyzw/rgba/stpq)"),
                    "use letters from a single channel family within one swizzle mask",
                ));
            }
        } else {
            set_kind = Some(set_id);
        }

        if lane >= max_lanes {
            return Err(KslError::new(
                "KSL_INVALID_SWIZZLE",
                Some(node_id),
                format!("swizzle channel '{ch}' out of bounds for input type '{input_ty}'"),
                "only swizzle channels present in the input vector width",
            ));
        }

        canonical.push(canon_ch);
    }

    Ok(canonical)
}

fn infer_op_type(
    node_id: &str,
    op: &KslOp,
    id_map: &HashMap<&str, usize>,
    types: &[KslType],
) -> Result<KslType, KslError> {
    let ty_of = |name: &str| types[id_map[name]];
    match op {
        KslOp::WorldPos
        | KslOp::LocalPos
        | KslOp::Normal
        | KslOp::ViewDir
        | KslOp::SceneColor
        | KslOp::Vec3 { .. } => Ok(KslType::Vec3),
        KslOp::Uv | KslOp::ScreenUv | KslOp::Vec2 { .. } => Ok(KslType::Vec2),
        KslOp::VertexColor | KslOp::Vec4 { .. } => Ok(KslType::Vec4),
        KslOp::Time | KslOp::Param { .. } | KslOp::Depth | KslOp::Float { .. } => {
            Ok(KslType::Float)
        }

        KslOp::Abs { a }
        | KslOp::Floor { a }
        | KslOp::Fract { a }
        | KslOp::Sin { a }
        | KslOp::Cos { a }
        | KslOp::Sqrt { a }
        | KslOp::Exp { a }
        | KslOp::Neg { a }
        | KslOp::OneMinus { a } => Ok(ty_of(a)),

        KslOp::Normalize { a } => {
            let ta = ty_of(a);
            if ta.is_vector() {
                Ok(ta)
            } else {
                Err(KslError::new(
                    "KSL_TYPE_MISMATCH",
                    Some(node_id),
                    format!("normalize expects vec2/vec3/vec4, got '{ta}'"),
                    "pass a vector node into normalize",
                ))
            }
        }
        KslOp::Length { .. } => Ok(KslType::Float),

        KslOp::Add { .. }
        | KslOp::Sub { .. }
        | KslOp::Mul { .. }
        | KslOp::Div { .. }
        | KslOp::Pow { .. }
        | KslOp::Mod { .. }
        | KslOp::Min { .. }
        | KslOp::Max { .. }
        | KslOp::Step { .. }
        | KslOp::Dot { .. }
        | KslOp::Cross { .. }
        | KslOp::Reflect { .. }
        | KslOp::Clamp { .. }
        | KslOp::Mix { .. }
        | KslOp::Smoothstep { .. } => infer_math_op_type(node_id, op, &ty_of),

        _ => infer_construct_or_noise_type(node_id, op, &ty_of),
    }
}

fn infer_math_op_type(
    node_id: &str,
    op: &KslOp,
    ty_of: &dyn Fn(&str) -> KslType,
) -> Result<KslType, KslError> {
    match op {
        KslOp::Add { a, b }
        | KslOp::Sub { a, b }
        | KslOp::Mul { a, b }
        | KslOp::Div { a, b }
        | KslOp::Pow { a, b }
        | KslOp::Mod { a, b }
        | KslOp::Min { a, b }
        | KslOp::Max { a, b }
        | KslOp::Step { a, b } => {
            let (ta, tb) = (ty_of(a), ty_of(b));
            broadcast_binary(ta, tb).ok_or_else(|| {
                KslError::new(
                    "KSL_TYPE_MISMATCH",
                    Some(node_id),
                    format!("incompatible operand types '{ta}' and '{tb}'"),
                    "match vector widths or broadcast a float scalar against a vector",
                )
            })
        }
        KslOp::Dot { a, b } => {
            let (ta, tb) = (ty_of(a), ty_of(b));
            if ta == tb && ta.is_vector() {
                Ok(KslType::Float)
            } else {
                Err(KslError::new(
                    "KSL_TYPE_MISMATCH",
                    Some(node_id),
                    format!("dot requires matching vector types, got '{ta}' and '{tb}'"),
                    "connect two vectors of identical width (vec2, vec3, or vec4)",
                ))
            }
        }
        KslOp::Cross { a, b } => {
            let (ta, tb) = (ty_of(a), ty_of(b));
            if ta == KslType::Vec3 && tb == KslType::Vec3 {
                Ok(KslType::Vec3)
            } else {
                Err(KslError::new(
                    "KSL_TYPE_MISMATCH",
                    Some(node_id),
                    format!("cross requires vec3 inputs, got '{ta}' and '{tb}'"),
                    "connect two vec3 nodes to cross",
                ))
            }
        }
        KslOp::Reflect { a, b } => {
            let (ta, tb) = (ty_of(a), ty_of(b));
            if ta == tb && ta.is_vector() {
                Ok(ta)
            } else {
                Err(KslError::new(
                    "KSL_TYPE_MISMATCH",
                    Some(node_id),
                    format!("reflect requires matching vector types, got '{ta}' and '{tb}'"),
                    "connect incident and normal vectors of the same width",
                ))
            }
        }
        KslOp::Clamp { a, b, c } | KslOp::Mix { a, b, c } | KslOp::Smoothstep { a, b, c } => {
            let (ta, tb, tc) = (ty_of(a), ty_of(b), ty_of(c));
            broadcast_ternary(ta, tb, tc).ok_or_else(|| {
                KslError::new(
                    "KSL_TYPE_MISMATCH",
                    Some(node_id),
                    format!("incompatible ternary operand types '{ta}', '{tb}', '{tc}'"),
                    "use matching vector types or float scalars broadcast to one vector width",
                )
            })
        }
        _ => unreachable!("non-math op routed to infer_math_op_type"),
    }
}

fn infer_construct_or_noise_type(
    node_id: &str,
    op: &KslOp,
    ty_of: &dyn Fn(&str) -> KslType,
) -> Result<KslType, KslError> {
    match op {
        KslOp::Fresnel { power } => {
            if let Some(p) = power {
                let tp = ty_of(p);
                if tp != KslType::Float {
                    return Err(KslError::new(
                        "KSL_TYPE_MISMATCH",
                        Some(node_id),
                        format!("fresnel power must be float, got '{tp}'"),
                        "connect a float node to fresnel.power or omit it for default 5.0",
                    ));
                }
            }
            Ok(KslType::Float)
        }
        KslOp::MakeVec2 { x, y } => {
            expect_scalar_args(node_id, "make_vec2", &[ty_of(x), ty_of(y)])?;
            Ok(KslType::Vec2)
        }
        KslOp::MakeVec3 { x, y, z } => {
            expect_scalar_args(node_id, "make_vec3", &[ty_of(x), ty_of(y), ty_of(z)])?;
            Ok(KslType::Vec3)
        }
        KslOp::MakeVec4 { x, y, z, w } => {
            expect_scalar_args(
                node_id,
                "make_vec4",
                &[ty_of(x), ty_of(y), ty_of(z), ty_of(w)],
            )?;
            Ok(KslType::Vec4)
        }
        KslOp::Swizzle { a, mask } => {
            let canonical = parse_swizzle(node_id, ty_of(a), mask)?;
            KslType::from_components(canonical.len()).ok_or_else(|| {
                KslError::new(
                    "KSL_INVALID_SWIZZLE",
                    Some(node_id),
                    "invalid swizzle output width",
                    "use 1 to 4 channels",
                )
            })
        }
        KslOp::Noise2D { p } | KslOp::Fbm2D { p, .. } | KslOp::Voronoi2D { p } => {
            let tp = ty_of(p);
            if tp == KslType::Vec2 {
                Ok(KslType::Float)
            } else {
                Err(KslError::new(
                    "KSL_TYPE_MISMATCH",
                    Some(node_id),
                    format!("2D procedural noise expects vec2 coordinate, got '{tp}'"),
                    "pass a vec2 (such as uv or a swizzled coordinate) into p",
                ))
            }
        }
        KslOp::Noise3D { p } => {
            let tp = ty_of(p);
            if tp == KslType::Vec3 {
                Ok(KslType::Float)
            } else {
                Err(KslError::new(
                    "KSL_TYPE_MISMATCH",
                    Some(node_id),
                    format!("noise3d expects vec3 coordinate, got '{tp}'"),
                    "pass a vec3 (such as world_pos or local_pos) into p",
                ))
            }
        }
        KslOp::Checker { p, scale } => {
            let tp = ty_of(p);
            if tp != KslType::Vec2 && tp != KslType::Vec3 {
                return Err(KslError::new(
                    "KSL_TYPE_MISMATCH",
                    Some(node_id),
                    format!("checker expects vec2 or vec3 coordinate, got '{tp}'"),
                    "pass a vec2 or vec3 node into checker.p",
                ));
            }
            if let Some(s) = scale {
                let ts = ty_of(s);
                if ts != KslType::Float {
                    return Err(KslError::new(
                        "KSL_TYPE_MISMATCH",
                        Some(node_id),
                        format!("checker scale must be float, got '{ts}'"),
                        "connect a float node to checker.scale or omit it for scale 1.0",
                    ));
                }
            }
            Ok(KslType::Float)
        }
        _ => unreachable!("unexpected op routed to infer_construct_or_noise_type"),
    }
}

fn expect_scalar_args(node_id: &str, op_name: &str, args: &[KslType]) -> Result<(), KslError> {
    for &ty in args {
        if ty != KslType::Float {
            return Err(KslError::new(
                "KSL_TYPE_MISMATCH",
                Some(node_id),
                format!("{op_name} requires float components, got '{ty}'"),
                "extract scalar channels with swizzle or connect float nodes",
            ));
        }
    }
    Ok(())
}

fn resolve_output_hook(
    hook_name: &str,
    target: Option<&str>,
    expected: KslType,
    id_map: &HashMap<&str, usize>,
    types: &[KslType],
) -> Result<Option<usize>, KslError> {
    let Some(node_id) = target else {
        return Ok(None);
    };
    let Some(&idx) = id_map.get(node_id) else {
        return Err(KslError::new(
            "KSL_UNKNOWN_NODE",
            Some(node_id),
            format!("output '{hook_name}' references unknown node '{node_id}'"),
            "ensure every output hook points to a node id declared in graph.nodes",
        ));
    };
    let actual = types[idx];
    if actual != expected {
        return Err(KslError::new(
            "KSL_OUTPUT_TYPE_MISMATCH",
            Some(node_id),
            format!("output '{hook_name}' expects '{expected}', got '{actual}'"),
            format!("convert or construct a '{expected}' node for '{hook_name}'"),
        ));
    }
    Ok(Some(idx))
}

fn emit_node_statements(
    out: &mut String,
    lang: TargetLang,
    pfx: &str,
    nodes: &[KslNode],
    stage_nodes: &[usize],
    types: &[KslType],
    id_map: &HashMap<&str, usize>,
) -> Vec<usize> {
    let mut var_map = vec![usize::MAX; nodes.len()];
    for (slot, &node_idx) in stage_nodes.iter().enumerate() {
        var_map[node_idx] = slot;
        let ty = types[node_idx];
        let expr = emit_op_expr(lang, pfx, &nodes[node_idx].op, ty, types, id_map, &var_map);
        match lang {
            TargetLang::Glsl => {
                let _ = writeln!(out, "    {} ksl_v{slot} = {expr};", ty.glsl_type());
            }
            TargetLang::Wgsl => {
                let _ = writeln!(out, "    let ksl_v{slot}: {} = {expr};", ty.wgsl_type());
            }
        }
    }
    var_map
}

fn emit_op_expr(
    lang: TargetLang,
    pfx: &str,
    op: &KslOp,
    result_ty: KslType,
    types: &[KslType],
    id_map: &HashMap<&str, usize>,
    var_map: &[usize],
) -> String {
    let var_of = |name: &str| -> (String, KslType) {
        let idx = id_map[name];
        (format!("ksl_v{}", var_map[idx]), types[idx])
    };

    match op {
        KslOp::WorldPos => String::from("world_pos"),
        KslOp::LocalPos => String::from("local_pos"),
        KslOp::Normal => String::from("normal"),
        KslOp::ViewDir => String::from("view_dir"),
        KslOp::Uv => String::from("uv"),
        KslOp::VertexColor => String::from("vert_color"),
        KslOp::Time => String::from("time"),
        KslOp::Param { index } => param_expr(*index),
        KslOp::SceneColor => String::from("scene_color"),
        KslOp::ScreenUv => String::from("screen_uv"),
        KslOp::Depth => String::from("depth"),

        KslOp::Float { value } => fmt_f32(*value),
        KslOp::Vec2 { value } => format!(
            "{}({}, {})",
            ctor(lang, KslType::Vec2),
            fmt_f32(value[0]),
            fmt_f32(value[1])
        ),
        KslOp::Vec3 { value } => format!(
            "{}({}, {}, {})",
            ctor(lang, KslType::Vec3),
            fmt_f32(value[0]),
            fmt_f32(value[1]),
            fmt_f32(value[2])
        ),
        KslOp::Vec4 { value } => format!(
            "{}({}, {}, {}, {})",
            ctor(lang, KslType::Vec4),
            fmt_f32(value[0]),
            fmt_f32(value[1]),
            fmt_f32(value[2]),
            fmt_f32(value[3])
        ),

        KslOp::Abs { .. }
        | KslOp::Floor { .. }
        | KslOp::Fract { .. }
        | KslOp::Sin { .. }
        | KslOp::Cos { .. }
        | KslOp::Sqrt { .. }
        | KslOp::Exp { .. }
        | KslOp::Neg { .. }
        | KslOp::OneMinus { .. }
        | KslOp::Normalize { .. }
        | KslOp::Length { .. } => emit_unary_expr(lang, op, &var_of),

        KslOp::Add { .. }
        | KslOp::Sub { .. }
        | KslOp::Mul { .. }
        | KslOp::Div { .. }
        | KslOp::Pow { .. }
        | KslOp::Mod { .. }
        | KslOp::Min { .. }
        | KslOp::Max { .. }
        | KslOp::Step { .. }
        | KslOp::Dot { .. }
        | KslOp::Cross { .. }
        | KslOp::Reflect { .. }
        | KslOp::Clamp { .. }
        | KslOp::Mix { .. }
        | KslOp::Smoothstep { .. } => emit_math_expr(lang, op, result_ty, &var_of),

        _ => emit_construct_or_noise_expr(lang, pfx, op, result_ty, &var_of),
    }
}

fn emit_unary_expr(
    lang: TargetLang,
    op: &KslOp,
    var_of: &dyn Fn(&str) -> (String, KslType),
) -> String {
    match op {
        KslOp::Abs { a } => format!("abs({})", var_of(a).0),
        KslOp::Floor { a } => format!("floor({})", var_of(a).0),
        KslOp::Fract { a } => format!("fract({})", var_of(a).0),
        KslOp::Sin { a } => format!("sin({})", var_of(a).0),
        KslOp::Cos { a } => format!("cos({})", var_of(a).0),
        KslOp::Sqrt { a } => {
            let (va, ta) = var_of(a);
            let z = splat_scalar(lang, ta, "0.0");
            format!("sqrt(max({va}, {z}))")
        }
        KslOp::Exp { a } => {
            let (va, ta) = var_of(a);
            let lo = splat_scalar(lang, ta, "-80.0");
            let hi = splat_scalar(lang, ta, "80.0");
            format!("exp(clamp({va}, {lo}, {hi}))")
        }
        KslOp::Neg { a } => format!("(-{})", var_of(a).0),
        KslOp::OneMinus { a } => {
            let (va, ta) = var_of(a);
            let one = splat_scalar(lang, ta, "1.0");
            format!("({one} - {va})")
        }
        KslOp::Normalize { a } => format!("normalize({})", var_of(a).0),
        KslOp::Length { a } => format!("length({})", var_of(a).0),
        _ => unreachable!("non-unary op routed to emit_unary_expr"),
    }
}

fn emit_math_expr(
    lang: TargetLang,
    op: &KslOp,
    result_ty: KslType,
    var_of: &dyn Fn(&str) -> (String, KslType),
) -> String {
    match op {
        KslOp::Add { a, b } => emit_binary_infix(lang, "+", a, b, result_ty, var_of),
        KslOp::Sub { a, b } => emit_binary_infix(lang, "-", a, b, result_ty, var_of),
        KslOp::Mul { a, b } => emit_binary_infix(lang, "*", a, b, result_ty, var_of),
        KslOp::Div { a, b } => emit_binary_infix(lang, "/", a, b, result_ty, var_of),
        KslOp::Pow { a, b } => {
            let (va, ta) = var_of(a);
            let (vb, tb) = var_of(b);
            let pa = promote(lang, &va, ta, result_ty);
            let pb = promote(lang, &vb, tb, result_ty);
            let z = splat_scalar(lang, result_ty, "0.0");
            format!("pow(max({pa}, {z}), {pb})")
        }
        KslOp::Mod { a, b } => {
            let (va, ta) = var_of(a);
            let (vb, tb) = var_of(b);
            let pa = promote(lang, &va, ta, result_ty);
            let pb = promote(lang, &vb, tb, result_ty);
            match lang {
                TargetLang::Glsl => format!("mod({pa}, {pb})"),
                TargetLang::Wgsl => format!("({pa} - {pb} * floor({pa} / {pb}))"),
            }
        }
        KslOp::Min { a, b } => emit_binary_fn(lang, "min", a, b, result_ty, var_of),
        KslOp::Max { a, b } => emit_binary_fn(lang, "max", a, b, result_ty, var_of),
        KslOp::Step { a, b } => emit_binary_fn(lang, "step", a, b, result_ty, var_of),
        KslOp::Dot { a, b } => format!("dot({}, {})", var_of(a).0, var_of(b).0),
        KslOp::Cross { a, b } => format!("cross({}, {})", var_of(a).0, var_of(b).0),
        KslOp::Reflect { a, b } => format!("reflect({}, {})", var_of(a).0, var_of(b).0),
        KslOp::Clamp { a, b, c } => emit_ternary_fn(lang, "clamp", a, b, c, result_ty, var_of),
        KslOp::Mix { a, b, c } => emit_ternary_fn(lang, "mix", a, b, c, result_ty, var_of),
        KslOp::Smoothstep { a, b, c } => {
            emit_ternary_fn(lang, "smoothstep", a, b, c, result_ty, var_of)
        }
        _ => unreachable!("non-math op routed to emit_math_expr"),
    }
}

fn emit_construct_or_noise_expr(
    lang: TargetLang,
    pfx: &str,
    op: &KslOp,
    result_ty: KslType,
    var_of: &dyn Fn(&str) -> (String, KslType),
) -> String {
    match op {
        KslOp::Fresnel { power } => {
            let p_expr = power.as_deref().map_or_else(
                || String::from("5.0"),
                |name| format!("max({}, 0.0001)", var_of(name).0),
            );
            format!(
                "pow(clamp(1.0 - max(dot(normalize(normal), normalize(view_dir)), 0.0), 0.0, 1.0), {p_expr})"
            )
        }
        KslOp::MakeVec2 { x, y } => format!(
            "{}({}, {})",
            ctor(lang, KslType::Vec2),
            var_of(x).0,
            var_of(y).0
        ),
        KslOp::MakeVec3 { x, y, z } => format!(
            "{}({}, {}, {})",
            ctor(lang, KslType::Vec3),
            var_of(x).0,
            var_of(y).0,
            var_of(z).0
        ),
        KslOp::MakeVec4 { x, y, z, w } => format!(
            "{}({}, {}, {}, {})",
            ctor(lang, KslType::Vec4),
            var_of(x).0,
            var_of(y).0,
            var_of(z).0,
            var_of(w).0
        ),
        KslOp::Swizzle { a, mask } => {
            let (va, ta) = var_of(a);
            let canonical = parse_swizzle("", ta, mask).unwrap_or_else(|_| String::from("x"));
            if ta == KslType::Float {
                promote(lang, &va, KslType::Float, result_ty)
            } else {
                format!("{va}.{canonical}")
            }
        }
        KslOp::Noise2D { p } => format!("{pfx}noise2d({})", var_of(p).0),
        KslOp::Noise3D { p } => format!("{pfx}noise3d({})", var_of(p).0),
        KslOp::Fbm2D { p, octaves } => {
            let oct = octaves.unwrap_or(4);
            match lang {
                TargetLang::Glsl => format!("{pfx}fbm2d({}, {oct})", var_of(p).0),
                TargetLang::Wgsl => format!("{pfx}fbm2d({}, {oct}i)", var_of(p).0),
            }
        }
        KslOp::Voronoi2D { p } => format!("{pfx}voronoi2d({})", var_of(p).0),
        KslOp::Checker { p, scale } => {
            let (vp, tp) = var_of(p);
            let s = scale
                .as_deref()
                .map_or_else(|| String::from("1.0"), |name| var_of(name).0);
            if tp == KslType::Vec3 {
                format!("{pfx}checker3d({vp}, {s})")
            } else {
                format!("{pfx}checker2d({vp}, {s})")
            }
        }
        _ => unreachable!("unexpected op routed to emit_construct_or_noise_expr"),
    }
}

fn emit_binary_infix(
    lang: TargetLang,
    sym: &str,
    a: &str,
    b: &str,
    result_ty: KslType,
    var_of: &dyn Fn(&str) -> (String, KslType),
) -> String {
    let (va, ta) = var_of(a);
    let (vb, tb) = var_of(b);
    let pa = promote(lang, &va, ta, result_ty);
    let pb = promote(lang, &vb, tb, result_ty);
    format!("({pa} {sym} {pb})")
}

fn emit_binary_fn(
    lang: TargetLang,
    func: &str,
    a: &str,
    b: &str,
    result_ty: KslType,
    var_of: &dyn Fn(&str) -> (String, KslType),
) -> String {
    let (va, ta) = var_of(a);
    let (vb, tb) = var_of(b);
    let pa = promote(lang, &va, ta, result_ty);
    let pb = promote(lang, &vb, tb, result_ty);
    format!("{func}({pa}, {pb})")
}

fn emit_ternary_fn(
    lang: TargetLang,
    func: &str,
    a: &str,
    b: &str,
    c: &str,
    result_ty: KslType,
    var_of: &dyn Fn(&str) -> (String, KslType),
) -> String {
    let (va, ta) = var_of(a);
    let (vb, tb) = var_of(b);
    let (vc, tc) = var_of(c);
    let pa = promote(lang, &va, ta, result_ty);
    let pb = promote(lang, &vb, tb, result_ty);
    let pc = promote(lang, &vc, tc, result_ty);
    format!("{func}({pa}, {pb}, {pc})")
}

fn param_expr(index: u8) -> String {
    match index {
        0 => String::from("p0.x"),
        1 => String::from("p0.y"),
        2 => String::from("p0.z"),
        3 => String::from("p0.w"),
        4 => String::from("p1.x"),
        5 => String::from("p1.y"),
        6 => String::from("p1.z"),
        _ => String::from("p1.w"),
    }
}

const fn ctor(lang: TargetLang, ty: KslType) -> &'static str {
    match lang {
        TargetLang::Glsl => ty.glsl_type(),
        TargetLang::Wgsl => ty.wgsl_type(),
    }
}

fn promote(lang: TargetLang, expr: &str, from: KslType, to: KslType) -> String {
    if from == to {
        String::from(expr)
    } else {
        format!("{}({expr})", ctor(lang, to))
    }
}

fn splat_scalar(lang: TargetLang, ty: KslType, scalar_lit: &str) -> String {
    if ty == KslType::Float {
        String::from(scalar_lit)
    } else {
        format!("{}({scalar_lit})", ctor(lang, ty))
    }
}

fn fmt_f32(raw: f32) -> String {
    let v = if raw == 0.0 { 0.0 } else { raw };
    if v == 0.0 {
        return String::from("0.0");
    }
    let s = if v.abs() >= 1e-4 && v.abs() < 1e7 {
        format!("{v}")
    } else {
        format!("{v:e}")
    };
    if s.contains('.') {
        s
    } else if let Some((mant, exp)) = s.split_once('e') {
        format!("{mant}.0e{exp}")
    } else {
        format!("{s}.0")
    }
}

fn emit_helpers(out: &mut String, lang: TargetLang, pfx: &str, flags: HelperFlags) {
    match lang {
        TargetLang::Glsl => emit_glsl_helpers(out, pfx, flags),
        TargetLang::Wgsl => emit_wgsl_helpers(out, pfx, flags),
    }
}

fn emit_glsl_helpers(out: &mut String, pfx: &str, f: HelperFlags) {
    if f.has(HelperFlags::HASH21) {
        let _ = write!(
            out,
            "float {pfx}hash21(vec2 p) {{\n    vec3 p3 = fract(vec3(p.x, p.y, p.x) * 0.1031);\n    p3 += dot(p3, p3.yzx + 33.33);\n    return fract((p3.x + p3.y) * p3.z);\n}}\n\n"
        );
    }
    if f.has(HelperFlags::HASH22) {
        let _ = write!(
            out,
            "vec2 {pfx}hash22(vec2 p) {{\n    vec3 p3 = fract(vec3(p.x, p.y, p.x) * vec3(0.1031, 0.1030, 0.0973));\n    p3 += dot(p3, p3.yzx + 33.33);\n    return fract((p3.xx + p3.yz) * p3.zy);\n}}\n\n"
        );
    }
    if f.has(HelperFlags::HASH31) {
        let _ = write!(
            out,
            "float {pfx}hash31(vec3 p) {{\n    vec3 q = fract(p * 0.1031);\n    q += dot(q, q.yzx + 33.33);\n    return fract((q.x + q.y) * q.z);\n}}\n\n"
        );
    }
    if f.has(HelperFlags::NOISE2D) {
        let _ = write!(
            out,
            "float {pfx}noise2d(vec2 p) {{\n    vec2 i = floor(p);\n    vec2 f = fract(p);\n    vec2 u = f * f * (vec2(3.0) - 2.0 * f);\n    float a = {pfx}hash21(i);\n    float b = {pfx}hash21(i + vec2(1.0, 0.0));\n    float c = {pfx}hash21(i + vec2(0.0, 1.0));\n    float d = {pfx}hash21(i + vec2(1.0, 1.0));\n    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);\n}}\n\n"
        );
    }
    if f.has(HelperFlags::NOISE3D) {
        let _ = write!(
            out,
            "float {pfx}noise3d(vec3 p) {{\n    vec3 i = floor(p);\n    vec3 f = fract(p);\n    vec3 u = f * f * (vec3(3.0) - 2.0 * f);\n    float n000 = {pfx}hash31(i + vec3(0.0, 0.0, 0.0));\n    float n100 = {pfx}hash31(i + vec3(1.0, 0.0, 0.0));\n    float n010 = {pfx}hash31(i + vec3(0.0, 1.0, 0.0));\n    float n110 = {pfx}hash31(i + vec3(1.0, 1.0, 0.0));\n    float n001 = {pfx}hash31(i + vec3(0.0, 0.0, 1.0));\n    float n101 = {pfx}hash31(i + vec3(1.0, 0.0, 1.0));\n    float n011 = {pfx}hash31(i + vec3(0.0, 1.0, 1.0));\n    float n111 = {pfx}hash31(i + vec3(1.0, 1.0, 1.0));\n    float nx00 = mix(n000, n100, u.x);\n    float nx10 = mix(n010, n110, u.x);\n    float nx01 = mix(n001, n101, u.x);\n    float nx11 = mix(n011, n111, u.x);\n    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);\n}}\n\n"
        );
    }
    if f.has(HelperFlags::FBM2D) {
        let _ = write!(
            out,
            "float {pfx}fbm2d(vec2 p, int octaves) {{\n    float sum = 0.0;\n    float amp = 0.5;\n    float norm = 0.0;\n    vec2 pos = p;\n    for (int i = 0; i < 8; i++) {{\n        if (i >= octaves) {{ break; }}\n        sum += amp * {pfx}noise2d(pos);\n        norm += amp;\n        pos = vec2(pos.x * 1.6 - pos.y * 1.2, pos.x * 1.2 + pos.y * 1.6) + vec2(17.13, 31.71);\n        amp *= 0.5;\n    }}\n    return norm > 0.0 ? (sum / norm) : 0.0;\n}}\n\n"
        );
    }
    if f.has(HelperFlags::VORONOI2D) {
        let _ = write!(
            out,
            "float {pfx}voronoi2d(vec2 p) {{\n    vec2 n = floor(p);\n    vec2 f = fract(p);\n    float md = 8.0;\n    for (int j = -1; j <= 1; j++) {{\n        for (int i = -1; i <= 1; i++) {{\n            vec2 g = vec2(float(i), float(j));\n            vec2 o = {pfx}hash22(n + g);\n            vec2 r = g + o - f;\n            md = min(md, dot(r, r));\n        }}\n    }}\n    return sqrt(md);\n}}\n\n"
        );
    }
    if f.has(HelperFlags::CHECKER2D) {
        let _ = write!(
            out,
            "float {pfx}checker2d(vec2 p, float scale) {{\n    vec2 c = floor(p * scale);\n    float s = c.x + c.y;\n    return s - 2.0 * floor(s * 0.5);\n}}\n\n"
        );
    }
    if f.has(HelperFlags::CHECKER3D) {
        let _ = write!(
            out,
            "float {pfx}checker3d(vec3 p, float scale) {{\n    vec3 c = floor(p * scale);\n    float s = c.x + c.y + c.z;\n    return s - 2.0 * floor(s * 0.5);\n}}\n\n"
        );
    }
}

fn emit_wgsl_helpers(out: &mut String, pfx: &str, f: HelperFlags) {
    if f.has(HelperFlags::HASH21) {
        let _ = write!(
            out,
            "fn {pfx}hash21(p: vec2<f32>) -> f32 {{\n    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);\n    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));\n    return fract((p3.x + p3.y) * p3.z);\n}}\n\n"
        );
    }
    if f.has(HelperFlags::HASH22) {
        let _ = write!(
            out,
            "fn {pfx}hash22(p: vec2<f32>) -> vec2<f32> {{\n    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));\n    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));\n    return fract((p3.xx + p3.yz) * p3.zy);\n}}\n\n"
        );
    }
    if f.has(HelperFlags::HASH31) {
        let _ = write!(
            out,
            "fn {pfx}hash31(p: vec3<f32>) -> f32 {{\n    var q = fract(p * 0.1031);\n    q = q + vec3<f32>(dot(q, q.yzx + vec3<f32>(33.33)));\n    return fract((q.x + q.y) * q.z);\n}}\n\n"
        );
    }
    if f.has(HelperFlags::NOISE2D) {
        let _ = write!(
            out,
            "fn {pfx}noise2d(p: vec2<f32>) -> f32 {{\n    let i = floor(p);\n    let f = fract(p);\n    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);\n    let a = {pfx}hash21(i);\n    let b = {pfx}hash21(i + vec2<f32>(1.0, 0.0));\n    let c = {pfx}hash21(i + vec2<f32>(0.0, 1.0));\n    let d = {pfx}hash21(i + vec2<f32>(1.0, 1.0));\n    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);\n}}\n\n"
        );
    }
    if f.has(HelperFlags::NOISE3D) {
        let _ = write!(
            out,
            "fn {pfx}noise3d(p: vec3<f32>) -> f32 {{\n    let i = floor(p);\n    let f = fract(p);\n    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);\n    let n000 = {pfx}hash31(i + vec3<f32>(0.0, 0.0, 0.0));\n    let n100 = {pfx}hash31(i + vec3<f32>(1.0, 0.0, 0.0));\n    let n010 = {pfx}hash31(i + vec3<f32>(0.0, 1.0, 0.0));\n    let n110 = {pfx}hash31(i + vec3<f32>(1.0, 1.0, 0.0));\n    let n001 = {pfx}hash31(i + vec3<f32>(0.0, 0.0, 1.0));\n    let n101 = {pfx}hash31(i + vec3<f32>(1.0, 0.0, 1.0));\n    let n011 = {pfx}hash31(i + vec3<f32>(0.0, 1.0, 1.0));\n    let n111 = {pfx}hash31(i + vec3<f32>(1.0, 1.0, 1.0));\n    let nx00 = mix(n000, n100, u.x);\n    let nx10 = mix(n010, n110, u.x);\n    let nx01 = mix(n001, n101, u.x);\n    let nx11 = mix(n011, n111, u.x);\n    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);\n}}\n\n"
        );
    }
    if f.has(HelperFlags::FBM2D) {
        let _ = write!(
            out,
            "fn {pfx}fbm2d(p: vec2<f32>, octaves: i32) -> f32 {{\n    var sum: f32 = 0.0;\n    var amp: f32 = 0.5;\n    var norm: f32 = 0.0;\n    var pos: vec2<f32> = p;\n    for (var i: i32 = 0i; i < 8i; i = i + 1i) {{\n        if (i >= octaves) {{ break; }}\n        sum = sum + amp * {pfx}noise2d(pos);\n        norm = norm + amp;\n        pos = vec2<f32>(pos.x * 1.6 - pos.y * 1.2, pos.x * 1.2 + pos.y * 1.6) + vec2<f32>(17.13, 31.71);\n        amp = amp * 0.5;\n    }}\n    return select(0.0, sum / norm, norm > 0.0);\n}}\n\n"
        );
    }
    if f.has(HelperFlags::VORONOI2D) {
        let _ = write!(
            out,
            "fn {pfx}voronoi2d(p: vec2<f32>) -> f32 {{\n    let n = floor(p);\n    let f = fract(p);\n    var md: f32 = 8.0;\n    for (var j: i32 = -1i; j <= 1i; j = j + 1i) {{\n        for (var i: i32 = -1i; i <= 1i; i = i + 1i) {{\n            let g = vec2<f32>(f32(i), f32(j));\n            let o = {pfx}hash22(n + g);\n            let r = g + o - f;\n            md = min(md, dot(r, r));\n        }}\n    }}\n    return sqrt(md);\n}}\n\n"
        );
    }
    if f.has(HelperFlags::CHECKER2D) {
        let _ = write!(
            out,
            "fn {pfx}checker2d(p: vec2<f32>, scale: f32) -> f32 {{\n    let c = floor(p * scale);\n    let s = c.x + c.y;\n    return s - 2.0 * floor(s * 0.5);\n}}\n\n"
        );
    }
    if f.has(HelperFlags::CHECKER3D) {
        let _ = write!(
            out,
            "fn {pfx}checker3d(p: vec3<f32>, scale: f32) -> f32 {{\n    let c = floor(p * scale);\n    let s = c.x + c.y + c.z;\n    return s - 2.0 * floor(s * 0.5);\n}}\n\n"
        );
    }
}

fn fnv1a_64_parts(parts: &[&[u8]]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for part in parts {
        for &byte in *part {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(PRIME);
        }
    }
    hash
}

fn node(id: &str, op: KslOp) -> KslNode {
    KslNode {
        id: String::from(id),
        op,
    }
}

fn flt(id: &str, value: f32) -> KslNode {
    node(id, KslOp::Float { value })
}

fn vec2n(id: &str, value: [f32; 2]) -> KslNode {
    node(id, KslOp::Vec2 { value })
}

fn vec3n(id: &str, value: [f32; 3]) -> KslNode {
    node(id, KslOp::Vec3 { value })
}

fn addn(id: &str, a: &str, b: &str) -> KslNode {
    node(
        id,
        KslOp::Add {
            a: a.into(),
            b: b.into(),
        },
    )
}

fn subn(id: &str, a: &str, b: &str) -> KslNode {
    node(
        id,
        KslOp::Sub {
            a: a.into(),
            b: b.into(),
        },
    )
}

fn muln(id: &str, a: &str, b: &str) -> KslNode {
    node(
        id,
        KslOp::Mul {
            a: a.into(),
            b: b.into(),
        },
    )
}

fn mixn(id: &str, a: &str, b: &str, c: &str) -> KslNode {
    node(
        id,
        KslOp::Mix {
            a: a.into(),
            b: b.into(),
            c: c.into(),
        },
    )
}

fn smoothn(id: &str, a: &str, b: &str, c: &str) -> KslNode {
    node(
        id,
        KslOp::Smoothstep {
            a: a.into(),
            b: b.into(),
            c: c.into(),
        },
    )
}

fn swizn(id: &str, a: &str, mask: &str) -> KslNode {
    node(
        id,
        KslOp::Swizzle {
            a: a.into(),
            mask: mask.into(),
        },
    )
}

/// Return a built-in KSL preset graph by name.
///
/// Supported presets: `"plasma"`, `"energy_shield"`, `"lava"` (material graphs)
/// and `"retro_crt"` (post-process graph).
#[must_use]
pub fn preset_graph(name: &str) -> Option<KslGraph> {
    match name.trim().to_ascii_lowercase().as_str() {
        "plasma" => Some(preset_plasma()),
        "energy_shield" | "energy-shield" => Some(preset_energy_shield()),
        "lava" => Some(preset_lava()),
        "retro_crt" | "retro-crt" | "crt" => Some(preset_retro_crt()),
        _ => None,
    }
}

fn preset_plasma() -> KslGraph {
    KslGraph {
        name: String::from("plasma"),
        kind: KslKind::Material,
        nodes: vec![
            node("uv", KslOp::Uv),
            node("t", KslOp::Time),
            flt("uv_scale", 4.0),
            muln("uv_s", "uv", "uv_scale"),
            vec2n("drift_rate", [0.35, -0.25]),
            muln("drift", "drift_rate", "t"),
            addn("p_fbm", "uv_s", "drift"),
            node(
                "f",
                KslOp::Fbm2D {
                    p: "p_fbm".into(),
                    octaves: Some(4),
                },
            ),
            swizn("ux", "uv_s", "x"),
            swizn("uy", "uv_s", "y"),
            addn("w1_in", "ux", "t"),
            node("w1", KslOp::Sin { a: "w1_in".into() }),
            subn("w2_in", "uy", "t"),
            node("w2", KslOp::Cos { a: "w2_in".into() }),
            addn("w_sum", "w1", "w2"),
            flt("quarter", 0.25),
            muln("w_scaled", "w_sum", "quarter"),
            addn("phase", "f", "w_scaled"),
            vec3n("rgb_off", [0.0, 0.33, 0.67]),
            addn("phase_rgb", "phase", "rgb_off"),
            flt("tau", 6.283_185_5),
            muln("angle", "phase_rgb", "tau"),
            node("cos_v", KslOp::Cos { a: "angle".into() }),
            flt("half", 0.5),
            muln("cos_half", "cos_v", "half"),
            addn("base_col", "cos_half", "half"),
            flt("glow_gain", 1.4),
            muln("emissive_col", "base_col", "glow_gain"),
            flt("r_lo", 0.18),
            flt("r_hi", 0.42),
            mixn("rough", "r_lo", "r_hi", "f"),
            flt("metal", 0.15),
        ],
        outputs: KslOutputs {
            base_color: Some("base_col".into()),
            emissive: Some("emissive_col".into()),
            roughness: Some("rough".into()),
            metallic: Some("metal".into()),
            ..KslOutputs::default()
        },
    }
}

fn preset_energy_shield() -> KslGraph {
    KslGraph {
        name: String::from("energy_shield"),
        kind: KslKind::Material,
        nodes: vec![
            node("uv", KslOp::Uv),
            node("wp", KslOp::WorldPos),
            node("t", KslOp::Time),
            flt("cell_scale", 10.0),
            muln("uv_s", "uv", "cell_scale"),
            vec2n("scroll_v", [0.0, 0.45]),
            muln("scroll", "scroll_v", "t"),
            addn("cell_uv", "uv_s", "scroll"),
            node(
                "vor",
                KslOp::Voronoi2D {
                    p: "cell_uv".into(),
                },
            ),
            flt("e0", 0.35),
            flt("e1", 0.65),
            smoothn("grid_edge", "e0", "e1", "vor"),
            flt("fres_pow", 3.0),
            node(
                "fres",
                KslOp::Fresnel {
                    power: Some("fres_pow".into()),
                },
            ),
            swizn("wy", "wp", "y"),
            flt("scan_freq", 12.0),
            flt("scan_spd", 3.5),
            muln("wy_f", "wy", "scan_freq"),
            muln("t_f", "t", "scan_spd"),
            subn("scan_p", "wy_f", "t_f"),
            node("scan_s", KslOp::Sin { a: "scan_p".into() }),
            flt("half", 0.5),
            muln("scan_h", "scan_s", "half"),
            addn("scan_01", "scan_h", "half"),
            flt("scan_amp", 0.25),
            muln("scan_term", "scan_01", "scan_amp"),
            flt("grid_amp", 0.45),
            muln("grid_term", "grid_edge", "grid_amp"),
            addn("rim_grid", "fres", "grid_term"),
            addn("energy_raw", "rim_grid", "scan_term"),
            flt("zero", 0.0),
            flt("one", 1.0),
            node(
                "energy",
                KslOp::Clamp {
                    a: "energy_raw".into(),
                    b: "zero".into(),
                    c: "one".into(),
                },
            ),
            vec3n("core_col", [0.05, 0.35, 0.85]),
            vec3n("rim_col", [0.35, 0.95, 1.0]),
            mixn("base_col", "core_col", "rim_col", "energy"),
            flt("emit_gain", 2.2),
            muln("emit_s", "energy", "emit_gain"),
            muln("emissive_col", "rim_col", "emit_s"),
            flt("alpha_min", 0.15),
            flt("alpha_max", 0.92),
            mixn("alpha_out", "alpha_min", "alpha_max", "energy"),
            flt("rough", 0.12),
        ],
        outputs: KslOutputs {
            base_color: Some("base_col".into()),
            emissive: Some("emissive_col".into()),
            roughness: Some("rough".into()),
            alpha: Some("alpha_out".into()),
            ..KslOutputs::default()
        },
    }
}

fn preset_lava() -> KslGraph {
    KslGraph {
        name: String::from("lava"),
        kind: KslKind::Material,
        nodes: vec![
            node("wp", KslOp::WorldPos),
            node("nrm", KslOp::Normal),
            node("uv", KslOp::Uv),
            node("t", KslOp::Time),
            // Vertex bubbling displacement via 3D noise along surface normal
            flt("v_freq", 2.2),
            muln("wp_s", "wp", "v_freq"),
            vec3n("rise_dir", [0.0, 0.35, 0.0]),
            muln("rise", "rise_dir", "t"),
            addn("n3_p", "wp_s", "rise"),
            node("n3", KslOp::Noise3D { p: "n3_p".into() }),
            flt("half", 0.5),
            subn("n3_c", "n3", "half"),
            flt("disp_amp", 0.06),
            muln("disp_s", "n3_c", "disp_amp"),
            node("nrm_u", KslOp::Normalize { a: "nrm".into() }),
            muln("v_off", "nrm_u", "disp_s"),
            // Fragment crust + glowing molten magma fissures
            flt("uv_scale", 5.0),
            muln("uv_s", "uv", "uv_scale"),
            vec2n("flow_v", [0.12, 0.08]),
            muln("flow", "flow_v", "t"),
            addn("uv_flow", "uv_s", "flow"),
            node(
                "fbm",
                KslOp::Fbm2D {
                    p: "uv_flow".into(),
                    octaves: Some(5),
                },
            ),
            node(
                "vor",
                KslOp::Voronoi2D {
                    p: "uv_flow".into(),
                },
            ),
            mixn("heat_raw", "fbm", "vor", "half"),
            flt("c0", 0.38),
            flt("c1", 0.68),
            smoothn("molten", "c0", "c1", "heat_raw"),
            vec3n("rock_col", [0.06, 0.05, 0.05]),
            vec3n("magma_col", [1.0, 0.28, 0.03]),
            vec3n("hot_col", [1.0, 0.85, 0.25]),
            mixn("base_col", "rock_col", "magma_col", "molten"),
            muln("hot_sq", "molten", "molten"),
            mixn("glow_tint", "magma_col", "hot_col", "hot_sq"),
            flt("emit_gain", 3.5),
            muln("emit_w", "molten", "emit_gain"),
            muln("emissive_col", "glow_tint", "emit_w"),
            flt("r_rock", 0.92),
            flt("r_magma", 0.22),
            mixn("rough", "r_rock", "r_magma", "molten"),
            flt("metal", 0.05),
        ],
        outputs: KslOutputs {
            vertex_offset: Some("v_off".into()),
            base_color: Some("base_col".into()),
            emissive: Some("emissive_col".into()),
            roughness: Some("rough".into()),
            metallic: Some("metal".into()),
            ..KslOutputs::default()
        },
    }
}

fn preset_retro_crt() -> KslGraph {
    KslGraph {
        name: String::from("retro_crt"),
        kind: KslKind::Post,
        nodes: vec![
            node("sc", KslOp::SceneColor),
            node("suv", KslOp::ScreenUv),
            node("t", KslOp::Time),
            swizn("sy", "suv", "y"),
            flt("line_freq", 540.0),
            muln("sy_f", "sy", "line_freq"),
            flt("line_spd", 4.0),
            muln("t_drift", "t", "line_spd"),
            addn("scan_arg", "sy_f", "t_drift"),
            node(
                "scan_sin",
                KslOp::Sin {
                    a: "scan_arg".into(),
                },
            ),
            flt("half", 0.5),
            muln("scan_h", "scan_sin", "half"),
            addn("scan_01", "scan_h", "half"),
            flt("scan_lo", 0.78),
            flt("scan_hi", 1.04),
            mixn("scan_mul", "scan_lo", "scan_hi", "scan_01"),
            vec2n("center", [0.5, 0.5]),
            subn("delta", "suv", "center"),
            node("dist", KslOp::Length { a: "delta".into() }),
            flt("v0", 0.35),
            flt("v1", 0.85),
            smoothn("vig_edge", "v0", "v1", "dist"),
            node(
                "vig_inv",
                KslOp::OneMinus {
                    a: "vig_edge".into(),
                },
            ),
            flt("vig_floor", 0.35),
            flt("one", 1.0),
            mixn("vig", "vig_floor", "one", "vig_inv"),
            vec3n("phosphor", [1.03, 1.02, 0.96]),
            muln("tinted", "sc", "phosphor"),
            muln("mod_factor", "scan_mul", "vig"),
            muln("out_col", "tinted", "mod_factor"),
        ],
        outputs: KslOutputs {
            color: Some("out_col".into()),
            ..KslOutputs::default()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_graphs_compile_both_targets_cleanly() {
        for &name in PRESET_NAMES {
            let graph = preset_graph(name).expect("preset must exist");
            let validated = graph.validate().expect("preset must validate");
            assert_eq!(validated.node_count(), graph.nodes.len());
            assert!(validated.node_type(0).is_some());

            let roundtrip =
                KslGraph::from_json(&graph.to_json().expect("serialize")).expect("deserialize");
            assert_eq!(graph, roundtrip, "JSON roundtrip mismatch for {name}");

            match graph.kind {
                KslKind::Material => {
                    let compiled = graph.compile_material().expect("compile material");
                    assert_ne!(compiled.hash, 0);
                    assert!(compiled.glsl_vertex_fn.contains("vec3 ksl_vertex_offset("));
                    assert!(compiled.glsl_fragment_fn.contains("void ksl_eval_surface("));
                    assert!(compiled.wgsl_vertex_fn.contains("fn ksl_vertex_offset("));
                    assert!(compiled.wgsl_fragment_fn.contains("struct KslSurface"));
                    assert!(compiled.wgsl_fragment_fn.contains("fn ksl_eval_surface("));
                    assert_eq!(
                        compiled.has_vertex_offset,
                        name == "lava",
                        "unexpected vertex offset flag for {name}"
                    );
                }
                KslKind::Post => {
                    let compiled = graph.compile_post().expect("compile post");
                    assert_ne!(compiled.hash, 0);
                    assert!(compiled.glsl_post_fn.contains("vec3 ksl_eval_post("));
                    assert!(compiled.wgsl_post_fn.contains("fn ksl_eval_post("));
                }
            }
        }
        assert!(preset_graph("Energy-Shield").is_some());
        assert!(preset_graph("retro-crt").is_some());
        assert!(preset_graph("unknown_preset").is_none());
    }

    #[test]
    fn validation_rejects_cycles_and_self_loops() {
        let cyclic = KslGraph {
            name: "cycle".into(),
            kind: KslKind::Material,
            nodes: vec![
                addn("a", "b", "c"),
                node("b", KslOp::Sin { a: "a".into() }),
                flt("c", 1.0),
            ],
            outputs: KslOutputs::default(),
        };
        let err = cyclic.validate().expect_err("must reject cycle");
        assert_eq!(err.code, "KSL_CYCLE");
        assert!(err.to_string().contains("KSL_CYCLE"));

        let self_loop = KslGraph {
            name: "self_loop".into(),
            kind: KslKind::Material,
            nodes: vec![node("x", KslOp::Abs { a: "x".into() })],
            outputs: KslOutputs::default(),
        };
        let err = self_loop.validate().expect_err("must reject self-loop");
        assert_eq!(err.code, "KSL_CYCLE");
        assert_eq!(err.node_id.as_deref(), Some("x"));
    }

    #[test]
    fn validation_blocks_shader_injection_in_node_ids_and_names() {
        let bad_ids = [
            "",
            "1abc",
            "foo; discard;",
            "foo\nvoid evil(){}",
            "a-b",
            "a.b",
            "ksl*/int x;/*",
        ];
        for bad in bad_ids {
            let graph = KslGraph {
                name: "ok".into(),
                kind: KslKind::Material,
                nodes: vec![flt(bad, 1.0)],
                outputs: KslOutputs::default(),
            };
            let err = graph.validate().expect_err("must reject unsafe id");
            assert_eq!(err.code, "KSL_INVALID_ID", "id={bad:?}");
        }

        // Valid identifier names and malicious graph.name never appear in emitted shader code.
        let safe_graph = KslGraph {
            name: "*/ void injected() { discard; } /*".into(),
            kind: KslKind::Material,
            nodes: vec![
                flt("discard", 0.5),
                vec3n("vec4", [1.0, 0.5, 0.25]),
                muln("main", "vec4", "discard"),
            ],
            outputs: KslOutputs {
                base_color: Some("main".into()),
                ..KslOutputs::default()
            },
        };
        let compiled = safe_graph.compile_material().expect("must compile safely");
        for src in [
            &compiled.glsl_vertex_fn,
            &compiled.glsl_fragment_fn,
            &compiled.wgsl_vertex_fn,
            &compiled.wgsl_fragment_fn,
        ] {
            assert!(!src.contains("injected"));
            assert!(!src.contains("main"));
        }
        assert!(compiled.glsl_fragment_fn.contains("ksl_v0"));
        assert!(compiled.wgsl_fragment_fn.contains("ksl_v0"));
    }

    #[test]
    fn type_inference_and_scalar_broadcast_across_ops() {
        let graph = KslGraph {
            name: "broadcast".into(),
            kind: KslKind::Material,
            nodes: vec![
                node("wp", KslOp::WorldPos),
                flt("s", 2.0),
                flt("lo", 0.0),
                flt("hi", 1.0),
                node("t", KslOp::Time),
                muln("scaled", "wp", "s"),
                node(
                    "modded",
                    KslOp::Mod {
                        a: "scaled".into(),
                        b: "hi".into(),
                    },
                ),
                node(
                    "clamped",
                    KslOp::Clamp {
                        a: "modded".into(),
                        b: "lo".into(),
                        c: "hi".into(),
                    },
                ),
                smoothn("smoothed", "lo", "hi", "clamped"),
                mixn("mixed", "smoothed", "wp", "t"),
            ],
            outputs: KslOutputs {
                base_color: Some("mixed".into()),
                ..KslOutputs::default()
            },
        };

        let compiled = graph
            .compile_material()
            .expect("broadcast graph must compile");
        assert!(compiled.glsl_fragment_fn.contains("mod("));
        assert!(
            !compiled.wgsl_fragment_fn.contains("mod("),
            "WGSL must never emit mod()"
        );
        assert!(compiled.wgsl_fragment_fn.contains("floor("));
        assert!(compiled.wgsl_fragment_fn.contains("smoothstep(vec3<f32>("));
        assert!(compiled.wgsl_fragment_fn.contains("clamp("));
        assert!(compiled.glsl_fragment_fn.contains("2.0"));
        assert!(compiled.wgsl_fragment_fn.contains("2.0"));

        // Vec2 + Vec3 must fail type checking.
        let bad = KslGraph {
            name: "bad_types".into(),
            kind: KslKind::Material,
            nodes: vec![
                node("v2", KslOp::Uv),
                node("v3", KslOp::WorldPos),
                addn("sum", "v2", "v3"),
            ],
            outputs: KslOutputs::default(),
        };
        assert_eq!(bad.validate().unwrap_err().code, "KSL_TYPE_MISMATCH");
    }

    #[test]
    fn validation_enforces_limits_duplicates_and_kinds() {
        let too_many = KslGraph {
            name: "huge".into(),
            kind: KslKind::Material,
            nodes: (0..=MAX_KSL_NODES)
                .map(|i| flt(&format!("n{i}"), 1.0))
                .collect(),
            outputs: KslOutputs::default(),
        };
        assert_eq!(too_many.validate().unwrap_err().code, "KSL_TOO_MANY_NODES");

        let dup = KslGraph {
            name: "dup".into(),
            kind: KslKind::Material,
            nodes: vec![flt("x", 1.0), flt("x", 2.0)],
            outputs: KslOutputs::default(),
        };
        assert_eq!(dup.validate().unwrap_err().code, "KSL_DUPLICATE_NODE");

        let unknown = KslGraph {
            name: "unk".into(),
            kind: KslKind::Material,
            nodes: vec![node(
                "x",
                KslOp::Abs {
                    a: "missing".into(),
                },
            )],
            outputs: KslOutputs::default(),
        };
        assert_eq!(unknown.validate().unwrap_err().code, "KSL_UNKNOWN_NODE");

        let wrong_in = KslGraph {
            name: "wrong_in".into(),
            kind: KslKind::Material,
            nodes: vec![node("sc", KslOp::SceneColor)],
            outputs: KslOutputs::default(),
        };
        assert_eq!(wrong_in.validate().unwrap_err().code, "KSL_KIND_MISMATCH");

        let wrong_post = KslGraph {
            name: "wrong_post".into(),
            kind: KslKind::Post,
            nodes: vec![node("lp", KslOp::LocalPos)],
            outputs: KslOutputs::default(),
        };
        assert_eq!(wrong_post.validate().unwrap_err().code, "KSL_KIND_MISMATCH");

        let vs_view = KslGraph {
            name: "vs_view".into(),
            kind: KslKind::Material,
            nodes: vec![node("vd", KslOp::ViewDir)],
            outputs: KslOutputs {
                vertex_offset: Some("vd".into()),
                ..KslOutputs::default()
            },
        };
        assert_eq!(vs_view.validate().unwrap_err().code, "KSL_STAGE_MISMATCH");
    }

    #[test]
    fn validation_enforces_params_swizzles_outputs_and_json() {
        let bad_param = KslGraph {
            name: "bad_param".into(),
            kind: KslKind::Material,
            nodes: vec![node("p", KslOp::Param { index: 8 })],
            outputs: KslOutputs::default(),
        };
        assert_eq!(bad_param.validate().unwrap_err().code, "KSL_PARAM_RANGE");

        let nan_graph = KslGraph {
            name: "nan".into(),
            kind: KslKind::Material,
            nodes: vec![flt("x", f32::NAN)],
            outputs: KslOutputs::default(),
        };
        assert_eq!(nan_graph.validate().unwrap_err().code, "KSL_NON_FINITE");

        let bad_oct = KslGraph {
            name: "oct".into(),
            kind: KslKind::Material,
            nodes: vec![
                node("u", KslOp::Uv),
                node(
                    "f",
                    KslOp::Fbm2D {
                        p: "u".into(),
                        octaves: Some(9),
                    },
                ),
            ],
            outputs: KslOutputs::default(),
        };
        assert_eq!(bad_oct.validate().unwrap_err().code, "KSL_INVALID_OCTAVES");

        let bad_swiz = KslGraph {
            name: "swiz".into(),
            kind: KslKind::Material,
            nodes: vec![node("u", KslOp::Uv), swizn("z", "u", "xyz")],
            outputs: KslOutputs::default(),
        };
        assert_eq!(bad_swiz.validate().unwrap_err().code, "KSL_INVALID_SWIZZLE");

        let mixed_swiz = KslGraph {
            name: "swiz_mix".into(),
            kind: KslKind::Material,
            nodes: vec![node("wp", KslOp::WorldPos), swizn("m", "wp", "xr")],
            outputs: KslOutputs::default(),
        };
        assert_eq!(
            mixed_swiz.validate().unwrap_err().code,
            "KSL_INVALID_SWIZZLE"
        );

        let wrong_out_ty = KslGraph {
            name: "out_ty".into(),
            kind: KslKind::Material,
            nodes: vec![flt("f", 0.5)],
            outputs: KslOutputs {
                base_color: Some("f".into()),
                ..KslOutputs::default()
            },
        };
        assert_eq!(
            wrong_out_ty.validate().unwrap_err().code,
            "KSL_OUTPUT_TYPE_MISMATCH"
        );

        let wrong_out_kind = KslGraph {
            name: "out_kind".into(),
            kind: KslKind::Material,
            nodes: vec![vec3n("c", [1.0, 0.0, 0.0])],
            outputs: KslOutputs {
                color: Some("c".into()),
                ..KslOutputs::default()
            },
        };
        assert_eq!(
            wrong_out_kind.validate().unwrap_err().code,
            "KSL_OUTPUT_KIND_MISMATCH"
        );

        assert_eq!(
            preset_graph("retro_crt")
                .unwrap()
                .compile_material()
                .unwrap_err()
                .code,
            "KSL_WRONG_KIND"
        );
        assert_eq!(
            preset_graph("plasma")
                .unwrap()
                .compile_post()
                .unwrap_err()
                .code,
            "KSL_WRONG_KIND"
        );
        assert_eq!(
            KslGraph::from_json("{invalid").unwrap_err().code,
            "KSL_JSON_PARSE"
        );
    }

    #[test]
    fn empty_passthrough_and_lazy_helpers_and_stage_isolation() {
        let empty_mat = KslGraph::default().compile_material().expect("empty mat");
        assert!(!empty_mat.has_vertex_offset);
        assert!(empty_mat.glsl_vertex_fn.contains("return vec3(0.0);"));
        assert!(empty_mat.wgsl_fragment_fn.contains("return ksl_out;"));

        let empty_post = KslGraph {
            kind: KslKind::Post,
            ..KslGraph::default()
        }
        .compile_post()
        .expect("empty post");
        assert!(empty_post.glsl_post_fn.contains("return scene_color;"));
        assert!(empty_post.wgsl_post_fn.contains("return scene_color;"));

        // Vertex uses Noise3D while fragment uses Voronoi2D + Fresnel + Checker + Discard.
        let full = KslGraph {
            name: "full".into(),
            kind: KslKind::Material,
            nodes: vec![
                node("lp", KslOp::LocalPos),
                node("nrm", KslOp::Normal),
                node("uv", KslOp::Uv),
                node("p0", KslOp::Param { index: 0 }),
                node("p7", KslOp::Param { index: 7 }),
                node("n3", KslOp::Noise3D { p: "lp".into() }),
                muln("vdisp", "nrm", "n3"),
                node("vor", KslOp::Voronoi2D { p: "uv".into() }),
                node(
                    "chk",
                    KslOp::Checker {
                        p: "uv".into(),
                        scale: Some("p0".into()),
                    },
                ),
                node("fres", KslOp::Fresnel { power: None }),
                node(
                    "col",
                    KslOp::MakeVec3 {
                        x: "vor".into(),
                        y: "chk".into(),
                        z: "fres".into(),
                    },
                ),
                subn("cut", "vor", "p7"),
            ],
            outputs: KslOutputs {
                vertex_offset: Some("vdisp".into()),
                base_color: Some("col".into()),
                discard_if: Some("cut".into()),
                ..KslOutputs::default()
            },
        };
        let compiled = full.compile_material().expect("compile full");
        assert!(compiled.has_vertex_offset);
        assert!(compiled.glsl_vertex_fn.contains("ksl_vh_noise3d"));
        assert!(!compiled.glsl_vertex_fn.contains("voronoi2d"));
        assert!(compiled.glsl_fragment_fn.contains("ksl_h_voronoi2d"));
        assert!(compiled.glsl_fragment_fn.contains("ksl_h_checker2d"));
        assert!(!compiled.glsl_fragment_fn.contains("noise3d"));
        assert!(compiled.glsl_fragment_fn.contains("should_discard = ("));
        assert!(
            compiled
                .wgsl_fragment_fn
                .contains("ksl_out.discard_frag = (")
        );
        assert!(compiled.glsl_fragment_fn.contains("p0.x"));
        assert!(compiled.glsl_fragment_fn.contains("p1.w"));
    }

    #[test]
    fn json_aliases_and_float_formatting_work() {
        let json = r#"{
            "name": "alias_test",
            "kind": "material",
            "nodes": [
                { "id": "uv", "op": { "type": "uv" } },
                { "id": "n1", "op": { "type": "noise2d", "p": "uv" } },
                { "id": "n2", "op": { "type": "fbm_2d", "p": "uv", "octaves": 3 } },
                { "id": "n3", "op": { "type": "voronoi2d", "p": "uv" } },
                { "id": "rgb", "op": { "type": "make_vec3", "x": "n1", "y": "n2", "z": "n3" } }
            ],
            "outputs": { "emissive": "rgb" }
        }"#;
        let g = KslGraph::from_json(json).expect("parse json aliases");
        let c = g.compile_material().expect("compile json aliases");
        assert!(c.glsl_fragment_fn.contains("ksl_h_fbm2d("));
        assert!(c.wgsl_fragment_fn.contains("ksl_h_fbm2d("));

        for val in [0.0_f32, -0.0, 1.0, -42.0, 0.25, 1e-6, -2.5e-8, 1e12] {
            let s = fmt_f32(val);
            assert!(s.contains('.'), "missing decimal point for {val} -> {s}");
        }
    }

    fn all_ops_base_nodes() -> Vec<KslNode> {
        vec![
            node("wp", KslOp::WorldPos),
            node("nrm", KslOp::Normal),
            node("vd", KslOp::ViewDir),
            node("uv", KslOp::Uv),
            node("vc", KslOp::VertexColor),
            node("t", KslOp::Time),
            flt("f1", 1.5),
            vec2n("v2", [2.0, 3.0]),
            vec3n("v3", [0.2, 0.4, 0.6]),
            node(
                "v4",
                KslOp::Vec4 {
                    value: [1.0, 2.0, 3.0, 4.0],
                },
            ),
            node("a1", KslOp::Abs { a: "wp".into() }),
            node("a2", KslOp::Floor { a: "a1".into() }),
            node("a3", KslOp::Fract { a: "wp".into() }),
            node("a4", KslOp::Sin { a: "a3".into() }),
            node("a5", KslOp::Cos { a: "a4".into() }),
            node("a6", KslOp::Sqrt { a: "a1".into() }),
            node("a7", KslOp::Exp { a: "a5".into() }),
            node("a8", KslOp::Neg { a: "a7".into() }),
            node("a9", KslOp::OneMinus { a: "a6".into() }),
            node("n_u", KslOp::Normalize { a: "nrm".into() }),
            node("l_v", KslOp::Length { a: "v4".into() }),
        ]
    }

    fn all_ops_combinator_nodes() -> Vec<KslNode> {
        vec![
            node(
                "d_v",
                KslOp::Dot {
                    a: "n_u".into(),
                    b: "vd".into(),
                },
            ),
            node(
                "c_v",
                KslOp::Cross {
                    a: "n_u".into(),
                    b: "v3".into(),
                },
            ),
            node(
                "r_v",
                KslOp::Reflect {
                    a: "vd".into(),
                    b: "n_u".into(),
                },
            ),
            node(
                "p_v",
                KslOp::Pow {
                    a: "a3".into(),
                    b: "f1".into(),
                },
            ),
            node(
                "mn",
                KslOp::Min {
                    a: "c_v".into(),
                    b: "r_v".into(),
                },
            ),
            node(
                "mx",
                KslOp::Max {
                    a: "mn".into(),
                    b: "p_v".into(),
                },
            ),
            node(
                "st",
                KslOp::Step {
                    a: "f1".into(),
                    b: "mx".into(),
                },
            ),
            node(
                "mv2",
                KslOp::MakeVec2 {
                    x: "d_v".into(),
                    y: "l_v".into(),
                },
            ),
            node(
                "mv4",
                KslOp::MakeVec4 {
                    x: "d_v".into(),
                    y: "l_v".into(),
                    z: "t".into(),
                    w: "f1".into(),
                },
            ),
            swizn("sw3", "mv4", "stp"),
            swizn("f_swiz", "f1", "xxx"),
            node("n2", KslOp::Noise2D { p: "mv2".into() }),
            node(
                "chk3",
                KslOp::Checker {
                    p: "wp".into(),
                    scale: None,
                },
            ),
            addn("s1", "st", "sw3"),
            subn("s2", "s1", "f_swiz"),
            node(
                "s3",
                KslOp::Div {
                    a: "s2".into(),
                    b: "a9".into(),
                },
            ),
            addn("s4", "s3", "a8"),
            addn("s5", "s4", "a2"),
            addn("uv_add", "uv", "v2"),
            swizn("vc_x", "vc", "a"),
            node("uv_l", KslOp::Length { a: "uv_add".into() }),
            addn("mix_k", "n2", "chk3"),
            addn("final_s", "mix_k", "uv_l"),
            muln("out_col", "s5", "final_s"),
        ]
    }

    #[test]
    fn deterministic_hash_and_all_ops_compile() {
        let mut nodes = all_ops_base_nodes();
        nodes.extend(all_ops_combinator_nodes());
        let g = KslGraph {
            name: "all_ops".into(),
            kind: KslKind::Material,
            nodes,
            outputs: KslOutputs {
                base_color: Some("out_col".into()),
                alpha: Some("vc_x".into()),
                ..KslOutputs::default()
            },
        };
        let c1 = g.compile_material().expect("compile all_ops 1");
        let c2 = g.compile_material().expect("compile all_ops 2");
        assert_eq!(c1, c2);
        assert!(!c1.wgsl_fragment_fn.contains(".stp"));
        assert!(c1.wgsl_fragment_fn.contains(".xyz"));
    }
}
