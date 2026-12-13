//! Mesh weights stay resident. Each skin has one small joint buffer shared
//! by all of its primitives, including the shadow and wireframe passes.
use super::{Bounds, Mesh, Plan, bind, gpu, uniform};
use crate::{Rig, Vertex, motion::Influence, world::Actor};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};
use wgpu::util::DeviceExt;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(super) struct PackedVertex {
    position: [f32; 3],
    uv: [f32; 2],
    joints: [u8; 4],
    weights: [f32; 4],
}
impl PackedVertex {
    fn new(v: &Vertex, source: &Influence) -> Self {
        let sum: f32 = source.weights.iter().sum();
        Self {
            position: v.position,
            uv: v.uv,
            joints: source
                .joints
                .map(|i| u8::try_from(i).expect("GPU palette capacity")),
            weights: source.weights.map(|w| w / sum),
        }
    }
}

// One interleaved buffer and one index buffer per actor. The projected path
// binds them once, then submits subranges even as skin and material change.
pub(super) struct PackedMesh {
    pub vertices: gpu::Buffer,
    pub indices: gpu::Buffer,
    pub format: gpu::IndexFormat,
}
fn pack(d: &gpu::Device, actor: &Actor, rig: &Rig, scene: &crate::Scene) -> PackedMesh {
    let count: usize = rig.gpu_bindings().map(|(_, _, rest, _)| rest.len()).sum();
    let mut vertices = Vec::with_capacity(count);
    let mut indices = Vec::new();
    for (geometry, _, rest, influences) in rig.gpu_bindings() {
        let offset = u32::try_from(vertices.len()).expect("validated skin vertex budget");
        vertices.extend(
            rest.iter()
                .zip(influences)
                .map(|(v, inf)| PackedVertex::new(v, inf)),
        );
        indices.extend(
            scene.geometries[actor.geometry.start + geometry]
                .indices
                .iter()
                .map(|&i| i + offset),
        );
    }
    let vertices = d.create_buffer_init(&gpu::util::BufferInitDescriptor {
        label: Some("skin vertices"),
        contents: bytemuck::cast_slice(&vertices),
        usage: gpu::BufferUsages::VERTEX,
    });
    let (indices, format) = super::resources::index_buffer(d, &indices, count);
    PackedMesh {
        vertices,
        indices,
        format,
    }
}

struct Palette {
    skin: usize,
    buffer: gpu::Buffer,
    group: gpu::BindGroup,
}
pub(super) struct Stream {
    pub actor: usize,
    pub start: u32,
    pub offset: u64,
    pub group: gpu::BindGroup,
    palette: usize,
    extents: Vec<(usize, Bounds)>,
}

#[derive(Default)]
pub(super) struct Skins {
    palettes: Vec<Vec<Palette>>,
    streams: Vec<Option<Stream>>,
    pub bytes: usize,
    models: Vec<Option<gpu::Buffer>>,
    packed: Vec<Option<PackedMesh>>,
    pub independent: bool,
}

// A convex combination of transformed points stays inside their union AABB.
// One box per active joint keeps animated limbs visible without scanning the
// vertices on the CPU every frame.
fn joint_bounds(rest: &[Vertex], influences: &[Influence], count: usize) -> Vec<(usize, Bounds)> {
    let mut boxes = vec![(Vec3::INFINITY, Vec3::NEG_INFINITY); count];
    for (v, inf) in rest.iter().zip(influences) {
        let p = Vec3::from(v.position);
        for (index, weight) in inf.joints.into_iter().zip(inf.weights) {
            if weight > 0. {
                let (lo, hi) = &mut boxes[usize::from(index)];
                *lo = lo.min(p);
                *hi = hi.max(p);
            }
        }
    }
    boxes
        .into_iter()
        .enumerate()
        .filter_map(|(index, (lo, hi))| {
            lo.is_finite().then_some((
                index,
                Bounds {
                    center: lo * 0.5 + hi * 0.5,
                    half: hi * 0.5 - lo * 0.5,
                },
            ))
        })
        .collect()
}

fn animated_bounds(extents: &[(usize, Bounds)], matrices: &[Mat4]) -> Bounds {
    let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for &(i, b) in extents {
        let m = matrices[i];
        let center = m.transform_point3(b.center);
        let half = Mat3::from_mat4(m).abs() * b.half;
        lo = lo.min(center - half);
        hi = hi.max(center + half);
    }
    Bounds {
        center: lo * 0.5 + hi * 0.5,
        half: hi * 0.5 - lo * 0.5,
    }
}

impl Skins {
    pub fn new(
        d: &gpu::Device,
        q: &gpu::Queue,
        globals: &gpu::BindGroupLayout,
        frame: &gpu::Buffer,
        actors: &[Actor],
        meshes: &[Mesh],
        scene: &crate::Scene,
    ) -> Self {
        let mut this = Self::default();
        this.streams.resize_with(meshes.len(), || None);
        for (id, actor) in actors.iter().enumerate() {
            let mut palettes = Vec::<Palette>::new();
            let mut model = None;
            let mut packed = None;
            if let Some(rig) = actor.rig.as_ref().filter(|r| r.gpu_compatible()) {
                packed = Some(pack(d, actor, rig, scene));
                let (mut offset, mut start) = (0, 0);
                let transform = uniform(d, size_of::<Mat4>());
                for (geometry, skin, rest, influences) in rig.gpu_bindings() {
                    let index = actor.geometry.start + geometry;
                    let palette =
                        palettes
                            .iter()
                            .position(|p| p.skin == skin)
                            .unwrap_or_else(|| {
                                let buffer = uniform(d, Rig::GPU_MAX_JOINTS * size_of::<Mat4>());
                                let group = bind(
                                    d,
                                    globals,
                                    &[
                                        frame.as_entire_binding(),
                                        buffer.as_entire_binding(),
                                        transform.as_entire_binding(),
                                    ],
                                );
                                this.bytes += size_of_val(rig.palette(skin));
                                palettes.push(Palette {
                                    skin,
                                    buffer,
                                    group,
                                });
                                palettes.len() - 1
                            });
                    q.write_buffer(&meshes[index].vertices, 0, bytemuck::cast_slice(rest));
                    this.streams[index] = Some(Stream {
                        actor: id,
                        start,
                        offset,
                        group: palettes[palette].group.clone(),
                        palette,
                        extents: joint_bounds(rest, influences, rig.palette(skin).len()),
                    });
                    start += meshes[index].count;
                    offset += (rest.len() * size_of::<PackedVertex>()) as u64;
                }
                model = Some(transform);
            }
            this.models.push(model);
            this.packed.push(packed);
            this.palettes.push(palettes);
        }
        this
    }

    pub fn mesh(&self, stream: &Stream) -> &PackedMesh {
        self.packed[stream.actor]
            .as_ref()
            .expect("mounted GPU actor")
    }

    pub fn project(&self, q: &gpu::Queue, actors: &[Actor], vp: Mat4) {
        if self.independent {
            return;
        }
        for (actor, buffer) in actors.iter().zip(&self.models) {
            if let Some(buffer) = buffer {
                q.write_buffer(buffer, 0, bytemuck::bytes_of(&(vp * actor.placement())));
            }
        }
    }

    pub fn get(&self, index: usize) -> Option<&Stream> {
        self.streams.get(index)?.as_ref()
    }
    pub fn active(&self, id: usize) -> bool {
        self.palettes.get(id).is_some_and(|p| !p.is_empty())
    }
    pub fn update(&self, q: &gpu::Queue, id: usize, actor: &Actor, plan: &mut Plan) {
        if !self.active(id) {
            return;
        }
        let rig = actor.rig.as_ref().expect("mounted skin");
        for p in &self.palettes[id] {
            q.write_buffer(&p.buffer, 0, bytemuck::cast_slice(rig.palette(p.skin)));
        }
        for index in actor.geometry.clone() {
            if let Some(s) = &self.streams[index] {
                let matrices = rig.palette(self.palettes[id][s.palette].skin);
                plan.update_bound(index, animated_bounds(&s.extents, matrices));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounds_contain_blends_under_rotation_scale_and_reflection() {
        let rest = [-1., 0.3, 2.].map(|x| Vertex {
            position: [x, x * x, 1.],
            ..Vertex::default()
        });
        let influences = [Influence {
            joints: [0, 1, 2, 2],
            weights: [1., 3., 0., 0.],
        }; 3];
        let matrices = [
            Mat4::from_scale(Vec3::new(-1., 2., 1.)),
            Mat4::from_rotation_z(1.7),
            Mat4::IDENTITY,
        ];
        let boxes = joint_bounds(&rest, &influences, 3);
        assert_eq!(boxes.len(), 2);
        let bound = animated_bounds(&boxes, &matrices);
        let mut out = rest;
        crate::motion::deform(&rest, &influences, &matrices, &[], &mut out).unwrap();
        for v in out {
            assert!(
                (Vec3::from(v.position) - bound.center)
                    .abs()
                    .cmple(bound.half + 1e-5)
                    .all()
            );
        }
        let packed = PackedVertex::new(&rest[0], &influences[0]);
        assert!((packed.weights[1] - 0.75).abs() < f32::EPSILON);
        assert_eq!(size_of::<PackedVertex>(), 40);
    }
}
