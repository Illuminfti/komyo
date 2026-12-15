//! Compact flat binary codec (`KMDL` / `KVRM`) bridging the Worker-side GLB/VRM/KTX2
//! parser (`web/pkg-assets`) and the lean main-thread WebGL 2 runtime (`web/pkg-core`).
//!
//! Zero external crates, zero `serde`, zero `unsafe`: bulk vertex, index, morph, matrix,
//! and transcoded GPU texture buffers serialize verbatim via `bytemuck` so Worker->Main
//! transfers finish in sub-millisecond time.

#![allow(dead_code)]

use crate::SmallMap;
use std::sync::Arc;

use anyhow::{Result, ensure};
use glam::{Mat4, Quat, Vec3, Vec4};

use crate::clip::{ChannelTrack, ClipInterpolation, FullClip, FullNode, WeightsTrack};
use crate::glb::rig::{Binding, Palette};
use crate::glb::{
    Node, Rig, SpringChain, SpringCollider, SpringColliderShape, SpringJoint, VrmExpression,
    VrmExpressionBind, VrmLookAtConfig, VrmLookAtRangeMap, VrmMaterialColorBind,
    VrmSpringBoneConfig, VrmaClip,
};
use crate::ktx2::{CompressedMipLevel, CompressedTexture, CompressedTextureFormat};
use crate::motion::Influence;
use crate::{
    CustomVertexAttr, Geometry, Instance, InstanceState, MToonParams, Material, MorphTargetData,
    SamplerFilter, SamplerWrap, Scene, Texture, TextureFormat2D, TextureRef, TextureSampler,
    Vertex,
};

const MAGIC_MODEL: &[u8; 4] = b"KMDL";
const MAGIC_VRMA: &[u8; 4] = b"KVRM";
const VERSION: u32 = 1;

/// Decoded model payload unpacked from `KMDL` bytes.
pub(crate) struct DecodedModel {
    pub scene: Scene,
    pub rig: Option<Rig>,
    pub bitmap_sources: Vec<Option<usize>>,
}

#[cfg(feature = "glb-parse")]
struct Writer {
    buf: Vec<u8>,
}

#[cfg(feature = "glb-parse")]
impl Writer {
    fn new(magic: [u8; 4], cap: usize) -> Self {
        let mut buf = Vec::with_capacity(cap);
        buf.extend_from_slice(&magic);
        buf.extend_from_slice(&VERSION.to_le_bytes());
        Self { buf }
    }

    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn usize(&mut self, v: usize) {
        self.u32(u32::try_from(v).unwrap_or(u32::MAX));
    }

    fn opt_usize(&mut self, v: Option<usize>) {
        self.u32(v.and_then(|n| u32::try_from(n).ok()).unwrap_or(u32::MAX));
    }

    fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn f32s(&mut self, s: &[f32]) {
        self.buf.extend_from_slice(bytemuck::cast_slice(s));
    }

    fn bytes(&mut self, b: &[u8]) {
        self.usize(b.len());
        self.buf.extend_from_slice(b);
    }

    fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }

    fn opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(v) => {
                self.u8(1);
                self.str(v);
            }
            None => self.u8(0),
        }
    }

    fn pod_slice<T: bytemuck::Pod>(&mut self, slice: &[T]) {
        self.usize(slice.len());
        self.buf.extend_from_slice(bytemuck::cast_slice(slice));
    }

    fn tex_ref(&mut self, r: Option<TextureRef>) {
        match r {
            Some(t) => {
                self.u8(1);
                self.usize(t.texture);
                self.f32s(&t.offset);
                self.f32s(&t.scale);
                self.f32(t.rotation);
            }
            None => self.u8(0),
        }
    }

    fn vec3(&mut self, v: Vec3) {
        self.f32s(&v.to_array());
    }

    fn quat(&mut self, q: Quat) {
        self.f32s(&q.to_array());
    }

    fn mat4(&mut self, m: Mat4) {
        self.f32s(&m.to_cols_array());
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    err: Option<&'static str>,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], magic: [u8; 4]) -> Result<Self> {
        ensure!(
            bytes.len() >= 8 && bytes[..4] == magic,
            "invalid binary header"
        );
        let ver = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        ensure!(ver == VERSION, "unsupported binary version");
        Ok(Self {
            bytes,
            pos: 8,
            err: None,
        })
    }

    #[inline]
    fn fail(&mut self, msg: &'static str) {
        if self.err.is_none() {
            self.err = Some(msg);
        }
    }

    #[inline]
    const fn failed(&self) -> bool {
        self.err.is_some()
    }

    #[inline(never)]
    fn finish(&self) -> Result<()> {
        if let Some(msg) = self.err {
            return Err(anyhow::Error::msg(msg));
        }
        Ok(())
    }

    #[inline(never)]
    fn take(&mut self, len: usize) -> &'a [u8] {
        if self.err.is_some() {
            return &[];
        }
        let Some(end) = self.pos.checked_add(len) else {
            self.fail("binary overflow");
            return &[];
        };
        let Some(slice) = self.bytes.get(self.pos..end) else {
            self.fail("unexpected EOF");
            return &[];
        };
        self.pos = end;
        slice
    }

    #[inline(never)]
    fn u8(&mut self) -> u8 {
        self.take(1).first().copied().unwrap_or(0)
    }

    #[inline(never)]
    fn bool(&mut self) -> bool {
        self.u8() != 0
    }

    #[inline(never)]
    fn u32(&mut self) -> u32 {
        let b = self.take(4);
        if b.len() < 4 {
            return 0;
        }
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }

    #[inline(never)]
    fn i32(&mut self) -> i32 {
        self.u32().cast_signed()
    }

    #[inline(never)]
    fn usize(&mut self) -> usize {
        self.u32() as usize
    }

    #[inline(never)]
    fn count(&mut self, max: usize) -> usize {
        let n = self.usize();
        if n > max {
            self.fail("binary count exceeds limit");
            return 0;
        }
        if self.failed() { 0 } else { n }
    }

    #[inline(never)]
    fn opt_usize(&mut self) -> Option<usize> {
        let v = self.u32();
        (v != u32::MAX).then_some(v as usize)
    }

    #[inline(never)]
    fn f32(&mut self) -> f32 {
        f32::from_bits(self.u32())
    }

    #[inline(never)]
    fn fill_f32(&mut self, dst: &mut [f32]) {
        let src = self.take(dst.len() * 4);
        if src.len() < dst.len() * 4 {
            return;
        }
        for (d, chunk) in dst.iter_mut().zip(src.chunks_exact(4)) {
            *d = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
    }

    #[inline]
    fn f32_arr<const N: usize>(&mut self) -> [f32; N] {
        let mut out = [0.0_f32; N];
        self.fill_f32(&mut out);
        out
    }

    #[inline]
    fn opt_f32_arr<const N: usize>(&mut self) -> Option<[f32; N]> {
        (self.u8() != 0).then(|| self.f32_arr())
    }

    #[inline(never)]
    fn usize_vec(&mut self, max: usize) -> Vec<usize> {
        let n = self.count(max);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.usize());
        }
        out
    }

    #[inline(never)]
    fn mat4_vec(&mut self, max: usize) -> Vec<Mat4> {
        let n = self.count(max);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.mat4());
        }
        out
    }

    #[inline(never)]
    fn bytes_vec(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.count(max_len);
        self.take(len).to_vec()
    }

    #[inline(never)]
    fn str(&mut self) -> String {
        let len = self.count(1 << 20);
        let b = self.take(len);
        if let Ok(s) = std::str::from_utf8(b) {
            s.to_owned()
        } else {
            self.fail("invalid UTF-8");
            String::new()
        }
    }

    #[inline(never)]
    fn opt_str(&mut self) -> Option<String> {
        if self.u8() == 0 {
            None
        } else {
            Some(self.str())
        }
    }

    #[inline(never)]
    fn pod_bytes(&mut self, max_items: usize, elem_size: usize) -> (usize, &'a [u8]) {
        let count = self.count(max_items);
        let Some(byte_len) = count.checked_mul(elem_size) else {
            self.fail("binary size overflow");
            return (0, &[]);
        };
        let raw = self.take(byte_len);
        if raw.len() != byte_len {
            return (0, &[]);
        }
        (count, raw)
    }

    #[inline(never)]
    fn pod_vec<T: bytemuck::Pod>(&mut self, max_items: usize) -> Vec<T> {
        let (count, raw) = self.pod_bytes(max_items, std::mem::size_of::<T>());
        let mut out = vec![T::zeroed(); count];
        if count > 0 {
            bytemuck::cast_slice_mut(&mut out).copy_from_slice(raw);
        }
        out
    }

    #[inline(never)]
    fn tex_ref(&mut self) -> Option<TextureRef> {
        if self.u8() == 0 {
            return None;
        }
        Some(TextureRef {
            texture: self.usize(),
            offset: self.f32_arr(),
            scale: self.f32_arr(),
            rotation: self.f32(),
        })
    }

    #[inline(never)]
    fn vec3(&mut self) -> Vec3 {
        Vec3::from_array(self.f32_arr())
    }

    #[inline(never)]
    fn quat(&mut self) -> Quat {
        Quat::from_array(self.f32_arr())
    }

    #[inline(never)]
    fn mat4(&mut self) -> Mat4 {
        Mat4::from_cols_array(&self.f32_arr())
    }
}

#[cfg(feature = "glb-parse")]
const fn wrap_u8(w: SamplerWrap) -> u8 {
    match w {
        SamplerWrap::Repeat => 0,
        SamplerWrap::ClampToEdge => 1,
        SamplerWrap::MirroredRepeat => 2,
    }
}

const fn u8_wrap(v: u8) -> SamplerWrap {
    match v {
        1 => SamplerWrap::ClampToEdge,
        2 => SamplerWrap::MirroredRepeat,
        _ => SamplerWrap::Repeat,
    }
}

#[cfg(feature = "glb-parse")]
const fn tex_fmt_u8(f: TextureFormat2D) -> u8 {
    match f {
        TextureFormat2D::Rgba8 => 0,
        TextureFormat2D::Rgba32f => 1,
        TextureFormat2D::Rgba16f => 2,
        TextureFormat2D::R8 => 3,
        TextureFormat2D::Rg8 => 4,
    }
}

const fn u8_tex_fmt(v: u8) -> TextureFormat2D {
    match v {
        1 => TextureFormat2D::Rgba32f,
        2 => TextureFormat2D::Rgba16f,
        3 => TextureFormat2D::R8,
        4 => TextureFormat2D::Rg8,
        _ => TextureFormat2D::Rgba8,
    }
}

#[cfg(feature = "glb-parse")]
const fn comp_fmt_u8(f: CompressedTextureFormat) -> u8 {
    match f {
        CompressedTextureFormat::Rgba8Unorm => 0,
        CompressedTextureFormat::Rgba16Float => 1,
        CompressedTextureFormat::Bc1Rgba => 2,
        CompressedTextureFormat::Bc3Rgba => 3,
        CompressedTextureFormat::Bc7Rgba => 4,
        CompressedTextureFormat::Etc2Rgb8 => 5,
        CompressedTextureFormat::Etc2Rgba8 => 6,
        CompressedTextureFormat::Astc4x4Rgba => 7,
        CompressedTextureFormat::BasisUastc => 8,
        CompressedTextureFormat::BasisEtc1s => 9,
        CompressedTextureFormat::BasisEtc1sRgba => 10,
    }
}

const fn u8_comp_fmt(v: u8) -> CompressedTextureFormat {
    match v {
        1 => CompressedTextureFormat::Rgba16Float,
        2 => CompressedTextureFormat::Bc1Rgba,
        3 => CompressedTextureFormat::Bc3Rgba,
        4 => CompressedTextureFormat::Bc7Rgba,
        5 => CompressedTextureFormat::Etc2Rgb8,
        6 => CompressedTextureFormat::Etc2Rgba8,
        7 => CompressedTextureFormat::Astc4x4Rgba,
        8 => CompressedTextureFormat::BasisUastc,
        9 => CompressedTextureFormat::BasisEtc1s,
        10 => CompressedTextureFormat::BasisEtc1sRgba,
        _ => CompressedTextureFormat::Rgba8Unorm,
    }
}

#[cfg(feature = "glb-parse")]
const fn interp_u8(i: ClipInterpolation) -> u8 {
    match i {
        ClipInterpolation::Step => 0,
        ClipInterpolation::Linear => 1,
        ClipInterpolation::CubicSpline => 2,
    }
}

const fn u8_interp(v: u8) -> ClipInterpolation {
    match v {
        0 => ClipInterpolation::Step,
        2 => ClipInterpolation::CubicSpline,
        _ => ClipInterpolation::Linear,
    }
}

/// Encode a parsed GLB/VRM [`Scene`], optional [`Rig`], and `bitmap_sources` into flat `KMDL` bytes.
#[cfg(feature = "glb-parse")]
#[allow(clippy::too_many_lines)]
pub(crate) fn encode_packed_model(
    scene: &Scene,
    rig: Option<&Rig>,
    bitmap_sources: &[Option<usize>],
) -> Vec<u8> {
    let mut w = Writer::new(*MAGIC_MODEL, 64 * 1024);
    w.f32(scene.front_yaw);

    // Geometries
    w.usize(scene.geometries.len());
    for g in &scene.geometries {
        w.pod_slice(&g.vertices);
        w.pod_slice(&g.indices);
    }

    // Geometry custom attributes (e.g. a_uv1)
    w.usize(scene.geometry_custom_attrs.len());
    for attrs in &scene.geometry_custom_attrs {
        w.usize(attrs.len());
        for a in attrs {
            w.str(&a.name);
            w.u32(a.divisor);
            w.pod_slice(&a.data);
        }
    }

    // GPU morph targets
    w.usize(scene.gpu_morph_targets.len());
    for opt in &scene.gpu_morph_targets {
        match opt {
            Some(m) => {
                w.u8(1);
                w.usize(m.target_count);
                w.pod_slice(&m.position_deltas);
                w.pod_slice(&m.normal_deltas);
                w.pod_slice(&m.weights);
            }
            None => w.u8(0),
        }
    }

    // Textures + samplers + formats + compressed_textures + bitmap_sources
    w.usize(scene.textures.len());
    for (i, tex) in scene.textures.iter().enumerate() {
        w.u32(tex.width);
        w.u32(tex.height);
        let samp = scene.texture_sampler(i);
        w.u8(wrap_u8(samp.wrap_u));
        w.u8(wrap_u8(samp.wrap_v));
        w.bool(samp.filter == SamplerFilter::Nearest);
        w.bool(samp.is_hdr_rgbm);
        w.bool(samp.linear);
        w.bool(samp.mipmaps);
        w.u8(samp.anisotropy);
        w.u8(tex_fmt_u8(scene.texture_format(i)));
        w.opt_usize(bitmap_sources.get(i).copied().flatten());
        if let Some(ct) = scene.compressed_texture_for(i) {
            w.u8(1);
            w.u32(ct.width);
            w.u32(ct.height);
            w.u8(comp_fmt_u8(ct.format));
            w.bool(ct.srgb);
            w.bool(ct.has_alpha);
            w.usize(ct.levels.len());
            for mip in &ct.levels {
                w.u32(mip.width);
                w.u32(mip.height);
                w.bytes(&mip.bytes);
            }
        } else {
            w.u8(0);
            w.bytes(&tex.rgba);
        }
    }

    // Materials
    w.usize(scene.materials.len());
    for m in &scene.materials {
        w.str(&m.name);
        w.f32s(&m.base_color);
        w.f32(m.metallic);
        w.f32(m.roughness);
        w.f32s(&m.emissive);
        w.tex_ref(m.base_map);
        w.tex_ref(m.normal_map);
        w.tex_ref(m.mr_map);
        w.tex_ref(m.emissive_map);
        w.tex_ref(m.occlusion);
        w.f32(m.normal_scale);
        w.f32(m.occlusion_strength);
        w.f32(m.alpha_cutoff);
        w.bool(m.blend);
        w.bool(m.double_sided);
        w.bool(m.unlit);
        w.bool(m.alpha_to_coverage);
        w.f32(m.clearcoat);
        w.f32(m.clearcoat_roughness);
        w.f32s(&m.sheen_color);
        w.f32(m.sheen_roughness);
        w.f32(m.transmission);
        w.f32(m.ior);
        w.f32(m.iridescence);
        w.f32(m.anisotropy);
        w.f32(m.anisotropy_rotation);
        w.f32(m.specular_intensity);
        w.f32s(&m.specular_color);
        w.f32(m.thickness);
        w.f32s(&m.attenuation_color);
        w.f32(m.attenuation_distance);
        w.u8(m.stylized_mode);
        w.f32(m.stylized_param);
        w.i32(m.render_order);
        match &m.mtoon {
            Some(mt) => {
                w.u8(1);
                w.f32s(&mt.shade_color);
                w.f32(mt.shading_shift);
                w.f32(mt.shading_toony);
                w.f32s(&mt.rim_color);
                w.f32(mt.rim_fresnel_power);
                w.f32(mt.rim_lift);
                w.f32s(&mt.matcap_factor);
                w.f32(mt.outline_width);
                w.f32s(&mt.outline_color);
                w.f32(mt.outline_lighting_mix);
                w.tex_ref(mt.shade_multiply_texture);
                w.tex_ref(mt.matcap_texture);
            }
            None => w.u8(0),
        }
    }

    // Instances + states
    w.usize(scene.instances.len());
    for (i, inst) in scene.instances.iter().enumerate() {
        w.usize(inst.geometry);
        w.usize(inst.material);
        w.mat4(inst.transform);
        let st = scene.instance_state(i);
        w.bool(st.visible);
        w.u32(st.layer_mask);
        w.bool(st.cast_shadow);
        match st.render_order {
            Some(ro) => {
                w.u8(1);
                w.i32(ro);
            }
            None => w.u8(0),
        }
    }

    // Optional Rig
    match rig {
        Some(r) => {
            w.u8(1);
            encode_rig(&mut w, r);
        }
        None => w.u8(0),
    }

    w.buf
}

#[cfg(feature = "glb-parse")]
#[allow(clippy::too_many_lines)]
fn encode_rig(w: &mut Writer, r: &Rig) {
    // Nodes
    w.usize(r.nodes.len());
    for nd in &r.nodes {
        w.str(&nd.name);
        w.usize(nd.children.len());
        for &c in &nd.children {
            w.usize(c);
        }
        match nd.matrix {
            Some(m) => {
                w.u8(1);
                w.f32s(&m);
            }
            None => w.u8(0),
        }
        match nd.rotation {
            Some(q) => {
                w.u8(1);
                w.f32s(&q);
            }
            None => w.u8(0),
        }
        match nd.scale {
            Some(s) => {
                w.u8(1);
                w.f32s(&s);
            }
            None => w.u8(0),
        }
        match nd.translation {
            Some(t) => {
                w.u8(1);
                w.f32s(&t);
            }
            None => w.u8(0),
        }
    }

    // Traversal order & committed rest worlds
    w.usize(r.order.len());
    for &(id, parent) in &r.order {
        w.usize(id);
        w.opt_usize(parent);
    }
    w.usize(r.committed_worlds.len());
    for &m in &r.committed_worlds {
        w.mat4(m);
    }

    // Humanoid map
    w.usize(r.humanoid.len());
    for (k, &v) in &r.humanoid {
        w.str(k);
        w.usize(v);
    }

    // Skin palettes (encoded by original glTF skin index)
    w.usize(r.skin_to_slot.len());
    for (skin_idx, &slot) in r.skin_to_slot.iter().enumerate() {
        if slot == usize::MAX {
            w.u8(0);
        } else {
            let pal = &r.palette_list[slot];
            w.u8(1);
            let _ = skin_idx;
            w.usize(pal.binds.len());
            for &(node_id, bind) in &pal.binds {
                w.usize(node_id);
                w.mat4(bind);
            }
            w.usize(pal.matrices.len());
            for &m in &pal.matrices {
                w.mat4(m);
            }
        }
    }

    // Bindings
    w.usize(r.bindings.len());
    for b in &r.bindings {
        w.usize(b.geometry);
        w.usize(b.skin);
        w.bool(b.flat);
        w.bool(b.weighted);
        w.pod_slice(&b.rest);
        w.usize(b.influences.len());
        for inf in b.influences.iter() {
            for j in inf.joints {
                w.buf.extend_from_slice(&j.to_le_bytes());
            }
            w.f32s(&inf.weights);
        }
    }

    // Draws
    w.usize(r.draws.len());
    for &(geom, node) in &r.draws {
        w.usize(geom);
        w.opt_usize(node);
    }

    // Spring bones
    match &r.spring_bones {
        Some(sb) => {
            w.u8(1);
            w.usize(sb.colliders.len());
            for col in &sb.colliders {
                w.usize(col.node);
                match col.shape {
                    SpringColliderShape::Sphere { offset, radius } => {
                        w.u8(0);
                        w.f32s(&offset);
                        w.f32(radius);
                    }
                    SpringColliderShape::Capsule {
                        offset,
                        tail,
                        radius,
                    } => {
                        w.u8(1);
                        w.f32s(&offset);
                        w.f32s(&tail);
                        w.f32(radius);
                    }
                }
            }
            w.usize(sb.chains.len());
            for ch in &sb.chains {
                w.str(&ch.name);
                w.opt_usize(ch.center);
                w.usize(ch.collider_indices.len());
                for &ci in &ch.collider_indices {
                    w.usize(ci);
                }
                w.usize(ch.joints.len());
                for j in &ch.joints {
                    w.usize(j.node);
                    w.f32(j.hit_radius);
                    w.f32(j.stiffness);
                    w.f32(j.gravity_power);
                    w.f32s(&j.gravity_dir);
                    w.f32(j.drag_force);
                }
            }
        }
        None => w.u8(0),
    }

    // Expressions
    w.usize(r.expressions.len());
    for ex in &r.expressions {
        w.str(&ex.name);
        w.opt_str(ex.preset.as_deref());
        w.bool(ex.is_binary);
        w.opt_str(ex.override_blink.as_deref());
        w.opt_str(ex.override_look_at.as_deref());
        w.opt_str(ex.override_mouth.as_deref());
        w.usize(ex.binds.len());
        for b in &ex.binds {
            w.opt_usize(b.node);
            w.opt_usize(b.mesh);
            w.opt_usize(b.geometry);
            w.usize(b.index);
            w.f32(b.weight);
        }
        w.usize(ex.material_color_binds.len());
        for mc in &ex.material_color_binds {
            w.opt_usize(mc.material);
            w.opt_str(mc.material_name.as_deref());
            w.str(&mc.kind);
            w.f32s(&mc.target_value);
        }
    }

    // LookAt
    match &r.look_at {
        Some(la) => {
            w.u8(1);
            w.str(&la.kind);
            w.f32s(&la.offset_from_head);
            w.opt_usize(la.first_person_bone);
            for rm in [
                la.horizontal_inner,
                la.horizontal_outer,
                la.vertical_down,
                la.vertical_up,
            ] {
                w.f32(rm.input_max_value);
                w.f32(rm.output_scale);
            }
        }
        None => w.u8(0),
    }

    // Morph target names
    w.usize(r.morph_target_names.len());
    for (&geom, names) in &r.morph_target_names {
        w.usize(geom);
        w.usize(names.len());
        for n in names {
            w.str(n);
        }
    }

    // First-person head instances & partitioned body/head index ranges
    w.usize(r.first_person_head_instances.len());
    for &i in &r.first_person_head_instances {
        w.usize(i);
    }
    w.usize(r.first_person_head_ranges.len());
    for &(g, body_count) in &r.first_person_head_ranges {
        w.usize(g);
        w.usize(body_count);
    }
    w.bool(r.is_vrm0);
}

/// Decode a `KMDL` binary buffer into a validated [`DecodedModel`] ready for mounting.
#[inline(never)]
#[allow(clippy::too_many_lines)]
pub(crate) fn decode_packed_model(bytes: &[u8]) -> Result<DecodedModel> {
    let mut r = Reader::new(bytes, *MAGIC_MODEL)?;
    let mut scene = Scene {
        front_yaw: r.f32(),
        ..Scene::default()
    };

    // Geometries
    let geom_count = r.count(16_384);
    scene.geometries.reserve(geom_count);
    for _ in 0..geom_count {
        if r.failed() {
            break;
        }
        let vertices = r.pod_vec::<Vertex>(2_000_000);
        let indices = r.pod_vec::<u32>(12_000_000);
        scene.geometries.push(Geometry { vertices, indices });
    }

    // Custom vertex attrs
    let attr_geom_count = r.count(16_384);
    if attr_geom_count > 0 {
        scene.geometry_custom_attrs.reserve(attr_geom_count);
        for _ in 0..attr_geom_count {
            if r.failed() {
                break;
            }
            let n = r.count(8);
            let mut list = Vec::with_capacity(n);
            for _ in 0..n {
                let name = r.str();
                let divisor = r.u32();
                let data = r.pod_vec::<[f32; 4]>(2_000_000);
                list.push(CustomVertexAttr {
                    name,
                    data,
                    divisor,
                });
            }
            scene.geometry_custom_attrs.push(list);
        }
    }

    // GPU morph targets
    let morph_len = r.count(16_384);
    if morph_len > 0 {
        scene.gpu_morph_targets.reserve(morph_len);
        for _ in 0..morph_len {
            if r.failed() {
                break;
            }
            if r.u8() == 0 {
                scene.gpu_morph_targets.push(None);
            } else {
                let target_count = r.usize();
                let pos = r.pod_vec::<[f32; 3]>(16_000_000);
                let nrm = r.pod_vec::<[f32; 3]>(16_000_000);
                let weights = r.pod_vec::<f32>(crate::MAX_MORPH_TARGETS);
                scene.gpu_morph_targets.push(Some(MorphTargetData {
                    target_count,
                    position_deltas: Arc::new(pos),
                    normal_deltas: Arc::new(nrm),
                    weights,
                }));
            }
        }
    }

    // Textures
    let tex_count = r.count(2048);
    scene.textures.reserve(tex_count);
    scene.texture_samplers.reserve(tex_count);
    scene.texture_formats.reserve(tex_count);
    let mut bitmap_sources = Vec::with_capacity(tex_count);
    for _ in 0..tex_count {
        if r.failed() {
            break;
        }
        let width = r.u32();
        let height = r.u32();
        let wrap_u = u8_wrap(r.u8());
        let wrap_v = u8_wrap(r.u8());
        let filter = if r.bool() {
            SamplerFilter::Nearest
        } else {
            SamplerFilter::Linear
        };
        let is_hdr_rgbm = r.bool();
        let linear = r.bool();
        let mipmaps = r.bool();
        let anisotropy = r.u8();
        let fmt = u8_tex_fmt(r.u8());
        let bmp_src = r.opt_usize();
        bitmap_sources.push(bmp_src);
        let sampler = TextureSampler {
            wrap_u,
            wrap_v,
            filter,
            is_hdr_rgbm,
            linear,
            mipmaps,
            anisotropy,
        };
        if r.u8() != 0 {
            let cw = r.u32();
            let ch = r.u32();
            let cfmt = u8_comp_fmt(r.u8());
            let srgb = r.bool();
            let has_alpha = r.bool();
            let mip_count = r.count(16);
            let mut levels = Vec::with_capacity(mip_count);
            for _ in 0..mip_count {
                let mw = r.u32();
                let mh = r.u32();
                let bytes = r.bytes_vec(64 << 20);
                levels.push(CompressedMipLevel {
                    width: mw,
                    height: mh,
                    bytes,
                });
            }
            let ct = CompressedTexture {
                width: cw,
                height: ch,
                format: cfmt,
                srgb,
                has_alpha,
                levels,
            };
            let idx = scene.textures.len();
            scene.textures.push(Texture {
                width: cw,
                height: ch,
                rgba: Vec::new(),
            });
            scene.texture_samplers.push(sampler);
            scene.texture_formats.push(fmt);
            scene.compressed_textures.resize(idx, None);
            scene.compressed_textures.push(Some(ct));
        } else {
            let rgba = r.bytes_vec(128 << 20);
            scene.textures.push(Texture {
                width,
                height,
                rgba,
            });
            scene.texture_samplers.push(sampler);
            scene.texture_formats.push(fmt);
        }
    }

    // Materials
    let mat_count = r.count(4096);
    scene.materials.reserve(mat_count);
    for _ in 0..mat_count {
        if r.failed() {
            break;
        }
        let mut m = Material {
            name: r.str(),
            base_color: r.f32_arr(),
            metallic: r.f32(),
            roughness: r.f32(),
            emissive: r.f32_arr(),
            base_map: r.tex_ref(),
            normal_map: r.tex_ref(),
            mr_map: r.tex_ref(),
            emissive_map: r.tex_ref(),
            occlusion: r.tex_ref(),
            normal_scale: r.f32(),
            occlusion_strength: r.f32(),
            alpha_cutoff: r.f32(),
            blend: r.bool(),
            double_sided: r.bool(),
            unlit: r.bool(),
            alpha_to_coverage: r.bool(),
            clearcoat: r.f32(),
            clearcoat_roughness: r.f32(),
            sheen_color: r.f32_arr(),
            sheen_roughness: r.f32(),
            transmission: r.f32(),
            ior: r.f32(),
            iridescence: r.f32(),
            anisotropy: r.f32(),
            anisotropy_rotation: r.f32(),
            specular_intensity: r.f32(),
            specular_color: r.f32_arr(),
            thickness: r.f32(),
            attenuation_color: r.f32_arr(),
            attenuation_distance: r.f32(),
            stylized_mode: r.u8(),
            stylized_param: r.f32(),
            render_order: r.i32(),
            ..Material::default()
        };
        if r.u8() != 0 {
            m.mtoon = Some(MToonParams {
                shade_color: r.f32_arr(),
                shading_shift: r.f32(),
                shading_toony: r.f32(),
                rim_color: r.f32_arr(),
                rim_fresnel_power: r.f32(),
                rim_lift: r.f32(),
                matcap_factor: r.f32_arr(),
                outline_width: r.f32(),
                outline_color: r.f32_arr(),
                outline_lighting_mix: r.f32(),
                shade_multiply_texture: r.tex_ref(),
                matcap_texture: r.tex_ref(),
            });
        }
        scene.materials.push(m);
    }

    // Instances + states
    let inst_count = r.count(262_144);
    scene.instances.reserve(inst_count);
    let mut states = Vec::with_capacity(inst_count);
    let mut any_custom_state = false;
    for _ in 0..inst_count {
        if r.failed() {
            break;
        }
        let geometry = r.usize();
        let material = r.usize();
        let transform = r.mat4();
        scene.instances.push(Instance {
            geometry,
            material,
            transform,
        });
        let visible = r.bool();
        let layer_mask = r.u32();
        let cast_shadow = r.bool();
        let render_order = if r.u8() != 0 { Some(r.i32()) } else { None };
        let st = InstanceState {
            visible,
            layer_mask,
            render_order,
            cast_shadow,
            frustum_culled: true,
        };
        if st != InstanceState::default() {
            any_custom_state = true;
        }
        states.push(st);
    }
    if any_custom_state {
        scene.instance_states = states;
    }

    let rig = if r.u8() != 0 {
        Some(decode_rig(&mut r))
    } else {
        None
    };
    r.finish()?;

    Ok(DecodedModel {
        scene,
        rig,
        bitmap_sources,
    })
}

#[inline(never)]
fn decode_rig_nodes(r: &mut Reader<'_>) -> Vec<Node> {
    let node_count = r.count(65_536);
    let mut nodes = Vec::with_capacity(node_count);
    for _ in 0..node_count {
        if r.failed() {
            break;
        }
        let name = r.str();
        let children = r.usize_vec(65_536);
        let matrix = r.opt_f32_arr();
        let rotation = r.opt_f32_arr();
        let scale = r.opt_f32_arr();
        let translation = r.opt_f32_arr();
        #[cfg(not(feature = "glb-parse"))]
        let _ = children;
        nodes.push(Node {
            name,
            #[cfg(feature = "glb-parse")]
            mesh: None,
            #[cfg(feature = "glb-parse")]
            children,
            matrix,
            rotation,
            scale,
            translation,
            #[cfg(feature = "glb-parse")]
            skin: None,
            #[cfg(feature = "glb-parse")]
            weights: Vec::new(),
        });
    }
    nodes
}

#[inline(never)]
fn decode_rig_palettes(r: &mut Reader<'_>) -> Vec<Option<Palette>> {
    let pal_len = r.count(1024);
    let mut palettes = Vec::with_capacity(pal_len);
    for _ in 0..pal_len {
        if r.failed() {
            break;
        }
        if r.u8() == 0 {
            palettes.push(None);
        } else {
            let bind_len = r.count(4096);
            let mut binds = Vec::with_capacity(bind_len);
            for _ in 0..bind_len {
                binds.push((r.usize(), r.mat4()));
            }
            let matrices = r.mat4_vec(4096);
            let staged = matrices.clone();
            palettes.push(Some(Palette {
                binds,
                matrices,
                staged,
            }));
        }
    }
    palettes
}

#[inline(never)]
fn decode_influences(r: &mut Reader<'_>) -> Arc<Vec<Influence>> {
    let inf_len = r.count(500_000);
    let mut influences = Vec::with_capacity(inf_len);
    for _ in 0..inf_len {
        let jb = r.take(8);
        let joints = if jb.len() == 8 {
            [
                u16::from_le_bytes([jb[0], jb[1]]),
                u16::from_le_bytes([jb[2], jb[3]]),
                u16::from_le_bytes([jb[4], jb[5]]),
                u16::from_le_bytes([jb[6], jb[7]]),
            ]
        } else {
            [0; 4]
        };
        let weights = r.f32_arr();
        influences.push(Influence { joints, weights });
    }
    Arc::new(influences)
}

#[inline(never)]
fn decode_rig_bindings(r: &mut Reader<'_>) -> Vec<Binding> {
    let bind_count = r.count(16_384);
    let mut bindings = Vec::with_capacity(bind_count);
    for _ in 0..bind_count {
        if r.failed() {
            break;
        }
        bindings.push(Binding {
            geometry: r.usize(),
            skin: r.usize(),
            palette_slot: usize::MAX,
            flat: r.bool(),
            weighted: r.bool(),
            rest: Arc::new(r.pod_vec::<Vertex>(500_000)),
            influences: decode_influences(r),
            scratch: Vec::new(),
        });
    }
    bindings
}

#[inline(never)]
fn decode_rig_look_at(r: &mut Reader<'_>) -> Option<VrmLookAtConfig> {
    if r.u8() == 0 {
        return None;
    }
    let kind = r.str();
    let offset_from_head = r.f32_arr();
    let first_person_bone = r.opt_usize();
    let mut rms = [VrmLookAtRangeMap::default(); 4];
    for rm in &mut rms {
        rm.input_max_value = r.f32();
        rm.output_scale = r.f32();
    }
    Some(VrmLookAtConfig {
        kind,
        offset_from_head,
        first_person_bone,
        horizontal_inner: rms[0],
        horizontal_outer: rms[1],
        vertical_down: rms[2],
        vertical_up: rms[3],
    })
}

#[inline(never)]
fn decode_rig(r: &mut Reader<'_>) -> Rig {
    let nodes = decode_rig_nodes(r);

    let order_len = r.count(65_536);
    let mut order = Vec::with_capacity(order_len);
    for _ in 0..order_len {
        order.push((r.usize(), r.opt_usize()));
    }
    let staged_worlds: Vec<Option<Mat4>> = r.mat4_vec(65_536).into_iter().map(Some).collect();

    let hum_len = r.count(512);
    let mut humanoid = SmallMap::new();
    for _ in 0..hum_len {
        humanoid.insert(r.str(), r.usize());
    }

    let palettes = decode_rig_palettes(r);
    let bindings = decode_rig_bindings(r);

    let draw_count = r.count(65_536);
    let mut draws = Vec::with_capacity(draw_count);
    for _ in 0..draw_count {
        draws.push((r.usize(), r.opt_usize()));
    }

    let spring_bones = decode_rig_spring_bones(r);
    let expressions = decode_rig_expressions(r);
    let look_at = decode_rig_look_at(r);

    let mtn_count = r.count(4096);
    let mut morph_target_names = SmallMap::new();
    for _ in 0..mtn_count {
        if r.failed() {
            break;
        }
        let g = r.usize();
        let nc = r.count(512);
        let mut names = Vec::with_capacity(nc);
        for _ in 0..nc {
            names.push(r.str());
        }
        morph_target_names.insert(g, names);
    }

    let first_person_head_instances = r.usize_vec(65_536);
    let fp_range_count = r.count(16_384);
    let mut first_person_head_ranges = Vec::with_capacity(fp_range_count);
    for _ in 0..fp_range_count {
        if r.failed() {
            break;
        }
        let g = r.usize();
        let body_count = r.usize();
        first_person_head_ranges.push((g, body_count));
    }

    let is_vrm0 = r.bool();

    Rig::from_packed_parts(
        humanoid,
        nodes,
        order,
        staged_worlds,
        palettes,
        bindings,
        draws,
        expressions,
        look_at,
        morph_target_names,
        first_person_head_instances,
        first_person_head_ranges,
        is_vrm0,
        spring_bones,
    )
}

#[inline(never)]
fn decode_rig_spring_bones(r: &mut Reader<'_>) -> Option<VrmSpringBoneConfig> {
    if r.u8() == 0 {
        return None;
    }
    let col_count = r.count(2048);
    let mut colliders = Vec::with_capacity(col_count);
    for _ in 0..col_count {
        let node = r.usize();
        let shape = match r.u8() {
            0 => SpringColliderShape::Sphere {
                offset: r.f32_arr(),
                radius: r.f32(),
            },
            1 => SpringColliderShape::Capsule {
                offset: r.f32_arr(),
                tail: r.f32_arr(),
                radius: r.f32(),
            },
            _ => {
                r.fail("invalid collider shape");
                SpringColliderShape::Sphere {
                    offset: [0.0; 3],
                    radius: 0.0,
                }
            }
        };
        colliders.push(SpringCollider { node, shape });
    }
    let ch_count = r.count(1024);
    let mut chains = Vec::with_capacity(ch_count);
    for _ in 0..ch_count {
        if r.failed() {
            break;
        }
        let name = r.str();
        let center = r.opt_usize();
        let collider_indices = r.usize_vec(2048);
        let j_count = r.count(512);
        let mut joints = Vec::with_capacity(j_count);
        for _ in 0..j_count {
            joints.push(SpringJoint {
                node: r.usize(),
                hit_radius: r.f32(),
                stiffness: r.f32(),
                gravity_power: r.f32(),
                gravity_dir: r.f32_arr(),
                drag_force: r.f32(),
            });
        }
        chains.push(SpringChain {
            name,
            joints,
            collider_indices,
            center,
        });
    }
    Some(VrmSpringBoneConfig { colliders, chains })
}

#[inline(never)]
fn decode_rig_expressions(r: &mut Reader<'_>) -> Vec<VrmExpression> {
    let expr_count = r.count(1024);
    let mut expressions = Vec::with_capacity(expr_count);
    for _ in 0..expr_count {
        if r.failed() {
            break;
        }
        let name = r.str();
        let preset = r.opt_str();
        let is_binary = r.bool();
        let override_blink = r.opt_str();
        let override_look_at = r.opt_str();
        let override_mouth = r.opt_str();
        let b_count = r.count(4096);
        let mut binds = Vec::with_capacity(b_count);
        for _ in 0..b_count {
            binds.push(VrmExpressionBind {
                node: r.opt_usize(),
                mesh: r.opt_usize(),
                geometry: r.opt_usize(),
                index: r.usize(),
                weight: r.f32(),
            });
        }
        let mc_count = r.count(1024);
        let mut material_color_binds = Vec::with_capacity(mc_count);
        for _ in 0..mc_count {
            material_color_binds.push(VrmMaterialColorBind {
                material: r.opt_usize(),
                material_name: r.opt_str(),
                kind: r.str(),
                target_value: r.f32_arr(),
            });
        }
        expressions.push(VrmExpression {
            name,
            preset,
            is_binary,
            binds,
            material_color_binds,
            override_blink,
            override_look_at,
            override_mouth,
        });
    }
    expressions
}

#[cfg(feature = "glb-parse")]
fn encode_track(w: &mut Writer, t: Option<&ChannelTrack>) {
    match t {
        Some(tr) => {
            w.u8(1);
            w.usize(tr.times.start);
            w.usize(tr.times.end);
            w.usize(tr.values.start);
            w.usize(tr.values.end);
            w.u8(interp_u8(tr.interpolation));
        }
        None => w.u8(0),
    }
}

#[inline(never)]
fn decode_track(r: &mut Reader<'_>) -> Option<ChannelTrack> {
    if r.u8() == 0 {
        return None;
    }
    let ts = r.usize();
    let te = r.usize();
    let vs = r.usize();
    let ve = r.usize();
    let interpolation = u8_interp(r.u8());
    Some(ChannelTrack {
        times: ts..te,
        values: vs..ve,
        interpolation,
    })
}

/// Encode a decoded [`VrmaClip`] into compact flat `KVRM` bytes.
#[cfg(feature = "glb-parse")]
pub(crate) fn encode_packed_vrma(vrma: &VrmaClip) -> Vec<u8> {
    let mut w = Writer::new(*MAGIC_VRMA, 16 * 1024);
    let c = &vrma.clip;
    w.f32(c.duration);
    w.bool(c.looping);
    w.usize(c.nodes.len());
    for nd in &c.nodes {
        w.vec3(nd.rest_translation);
        w.quat(nd.rest_rotation);
        w.vec3(nd.rest_scale);
        w.usize(nd.weight_range.start);
        w.usize(nd.weight_range.end);
        encode_track(&mut w, nd.translation.as_ref());
        encode_track(&mut w, nd.rotation.as_ref());
        encode_track(&mut w, nd.scale.as_ref());
        match &nd.weights {
            Some(wt) => {
                w.u8(1);
                w.usize(wt.times.start);
                w.usize(wt.times.end);
                w.usize(wt.values.start);
                w.usize(wt.values.end);
                w.usize(wt.target_count);
                w.u8(interp_u8(wt.interpolation));
            }
            None => w.u8(0),
        }
    }
    w.pod_slice(&c.rest_weights);
    w.pod_slice(&c.times);
    w.pod_slice(&c.vec3_values);
    w.pod_slice(&c.vec4_values);
    w.pod_slice(&c.weight_values);

    w.usize(vrma.human_bones.len());
    for (name, node) in &vrma.human_bones {
        w.str(name);
        w.usize(*node);
    }
    w.pod_slice(&vrma.rest_world_rotations);
    w.vec3(vrma.rest_hips_translation);
    w.pod_slice(&vrma.hips_parent_world_mat.to_cols_array());
    w.opt_usize(vrma.hips_node);
    w.f32(vrma.source_hips_height);
    w.usize(vrma.node_parents.len());
    for &p in &vrma.node_parents {
        w.opt_usize(p);
    }
    w.usize(vrma.expression_nodes.len());
    for (name, node) in &vrma.expression_nodes {
        w.str(name);
        w.usize(*node);
    }
    w.opt_usize(vrma.look_at_node);
    w.buf
}

/// Decode a `KVRM` binary buffer into a [`VrmaClip`].
#[inline(never)]
pub(crate) fn decode_packed_vrma(bytes: &[u8]) -> Result<VrmaClip> {
    let mut r = Reader::new(bytes, *MAGIC_VRMA)?;
    let duration = r.f32();
    let looping = r.bool();
    let node_count = r.count(65_536);
    let mut nodes = Vec::with_capacity(node_count);
    for _ in 0..node_count {
        if r.failed() {
            break;
        }
        let rest_translation = r.vec3();
        let rest_rotation = r.quat();
        let rest_scale = r.vec3();
        let ws = r.usize();
        let we = r.usize();
        let translation = decode_track(&mut r);
        let rotation = decode_track(&mut r);
        let scale = decode_track(&mut r);
        let weights = if r.u8() != 0 {
            let ts = r.usize();
            let te = r.usize();
            let vs = r.usize();
            let ve = r.usize();
            let target_count = r.usize();
            let interpolation = u8_interp(r.u8());
            Some(WeightsTrack {
                times: ts..te,
                values: vs..ve,
                target_count,
                interpolation,
            })
        } else {
            None
        };
        nodes.push(FullNode {
            rest_translation,
            rest_rotation,
            rest_scale,
            weight_range: ws..we,
            translation,
            rotation,
            scale,
            weights,
        });
    }
    let rest_weights = r.pod_vec::<f32>(65_536);
    let times = r.pod_vec::<f32>(2_000_000);
    let vec3_values = r.pod_vec::<Vec3>(2_000_000);
    let vec4_values = r.pod_vec::<Vec4>(2_000_000);
    let weight_values = r.pod_vec::<f32>(2_000_000);

    let hb_len = r.count(512);
    let mut human_bones = Vec::with_capacity(hb_len);
    for _ in 0..hb_len {
        human_bones.push((r.str(), r.usize()));
    }
    let rest_world_rotations = r.pod_vec::<Quat>(65_536);
    let rest_hips_translation = r.vec3();
    let hp_cols = r.pod_vec::<f32>(16);
    let hips_parent_world_mat = if hp_cols.len() == 16 {
        Mat4::from_cols_slice(&hp_cols)
    } else {
        Mat4::IDENTITY
    };
    let hips_node = r.opt_usize();
    let source_hips_height = r.f32();
    let np_len = r.count(65_536);
    let mut node_parents = Vec::with_capacity(np_len);
    for _ in 0..np_len {
        node_parents.push(r.opt_usize());
    }
    let expr_len = r.count(512);
    let mut expression_nodes = Vec::with_capacity(expr_len);
    for _ in 0..expr_len {
        expression_nodes.push((r.str(), r.usize()));
    }
    let look_at_node = r.opt_usize();
    r.finish()?;

    Ok(VrmaClip {
        clip: FullClip {
            duration,
            looping,
            nodes,
            rest_weights,
            times,
            vec3_values,
            vec4_values,
            weight_values,
        },
        human_bones,
        rest_world_rotations,
        rest_hips_translation,
        hips_parent_world_mat,
        hips_node,
        source_hips_height,
        node_parents,
        expression_nodes,
        look_at_node,
    })
}

#[cfg(all(test, feature = "glb-parse"))]
mod tests {
    use super::*;

    #[test]
    fn round_trips_scene_with_compressed_tex_and_mtoon() {
        let mut scene = Scene {
            front_yaw: std::f32::consts::PI,
            ..Scene::default()
        };
        scene.geometries.push(Geometry {
            vertices: vec![Vertex {
                position: [1.0, 2.0, 3.0],
                normal: [0.0, 1.0, 0.0],
                uv: [0.25, 0.75],
                color: [1.0; 4],
            }],
            indices: vec![0, 0, 0],
        });
        scene.textures.push(Texture {
            width: 1,
            height: 1,
            rgba: vec![255, 128, 64, 255],
        });
        scene.compressed_textures.push(Some(CompressedTexture {
            width: 4,
            height: 4,
            format: CompressedTextureFormat::Bc7Rgba,
            srgb: true,
            has_alpha: true,
            levels: vec![CompressedMipLevel {
                width: 4,
                height: 4,
                bytes: vec![7u8; 16],
            }],
        }));
        scene.materials.push(Material {
            name: "Idol".to_owned(),
            mtoon: Some(MToonParams {
                outline_width: 0.004,
                ..MToonParams::default()
            }),
            ..Material::default()
        });
        scene.instances.push(Instance {
            geometry: 0,
            material: 0,
            transform: Mat4::IDENTITY,
        });

        let packed = encode_packed_model(&scene, None, &[Some(0)]);
        let decoded = decode_packed_model(&packed).expect("decode KMDL");
        assert!((decoded.scene.front_yaw - scene.front_yaw).abs() < 1e-6);
        assert_eq!(decoded.scene.geometries.len(), 1);
        let p = decoded.scene.geometries[0].vertices[0].position;
        assert!(
            (p[0] - 1.0).abs() < 1e-6 && (p[1] - 2.0).abs() < 1e-6 && (p[2] - 3.0).abs() < 1e-6
        );
        assert_eq!(decoded.scene.materials[0].name, "Idol");
        assert!((decoded.scene.materials[0].mtoon.unwrap().outline_width - 0.004).abs() < 1e-6);
        assert_eq!(
            decoded.scene.compressed_texture_for(0).unwrap().format,
            CompressedTextureFormat::Bc7Rgba
        );
        assert_eq!(decoded.bitmap_sources, vec![Some(0)]);
    }
}
