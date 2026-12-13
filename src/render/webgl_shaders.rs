//! GLSL ES 3.00 shaders for the direct WebGL 2 backend.
//!
//! Geometry shaders output linear RGB into a 4x MSAA `RGBA8` renderbuffer
//! (matching `wgpu` linear MSAA resolve). A single 1x `Finish` pass applies
//! exact zero-`pow` IEC 61966-2-1 sRGB tone mapping and studio backdrop directly
//! into the default canvas framebuffer.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum ProgramKind {
    Finish = 0,
    ProjectSkin1IdRaw = 1,
    ProjectSkin1IdOpaque = 2,
    ProjectSkin1IdCutout = 3,
    ProjectSkin1Opaque = 4,
    ProjectSkin1Solid = 5,
    ProjectSkin1Cutout = 6,
    ProjectSkin4IdRaw = 7,
    ProjectSkin4IdOpaque = 8,
    ProjectSkin4IdCutout = 9,
    ProjectSkin4Opaque = 10,
    ProjectSkin4Solid = 11,
    ProjectSkin4Cutout = 12,
    Opaque = 13,
    OpaqueIdRaw = 14,
    OpaqueSolid = 15,
    Cutout = 16,
    OpaqueMvp = 17,
    OpaqueIdRawMvp = 18,
    OpaqueSolidMvp = 19,
    CutoutMvp = 20,
    SkinOpaque = 21,
    SkinCutout = 22,
    SkinOpaqueMvp = 23,
    SkinCutoutMvp = 24,
    Color = 25,
    SkinColor = 26,
    Lit = 27,
    SkinLit = 28,
    LitSimple = 29,
    LitSimpleTex = 30,
    SkinLitSimple = 31,
    SkinLitSimpleTex = 32,
    Wire = 33,
    SkinWire = 34,
    ShadowOpaque = 35,
    ShadowAlpha = 36,
    SkinShadowOpaque = 37,
    SkinShadowAlpha = 38,
}

impl ProgramKind {
    pub const COUNT: usize = 39;

    pub fn sources(self) -> (&'static str, &'static str) {
        match self {
            Self::Finish => (VS_FINISH, FS_FINISH),
            Self::ProjectSkin1IdRaw => (VS_PROJECTED_SKIN1_ID, FS_OPAQUE_RAW),
            Self::ProjectSkin1IdOpaque => (VS_PROJECTED_SKIN1_ID, FS_OPAQUE),
            Self::ProjectSkin1IdCutout => (VS_PROJECTED_SKIN1_ID, FS_CUTOUT),
            Self::ProjectSkin1Opaque => (VS_PROJECTED_SKIN1, FS_OPAQUE),
            Self::ProjectSkin1Solid => (VS_PROJECTED_SKIN1_SOLID, FS_OPAQUE_SOLID),
            Self::ProjectSkin1Cutout => (VS_PROJECTED_SKIN1, FS_CUTOUT),
            Self::ProjectSkin4IdRaw => (VS_PROJECTED_SKIN4_ID, FS_OPAQUE_RAW),
            Self::ProjectSkin4IdOpaque => (VS_PROJECTED_SKIN4_ID, FS_OPAQUE),
            Self::ProjectSkin4IdCutout => (VS_PROJECTED_SKIN4_ID, FS_CUTOUT),
            Self::ProjectSkin4Opaque => (VS_PROJECTED_SKIN4, FS_OPAQUE),
            Self::ProjectSkin4Solid => (VS_PROJECTED_SKIN4_SOLID, FS_OPAQUE_SOLID),
            Self::ProjectSkin4Cutout => (VS_PROJECTED_SKIN4, FS_CUTOUT),
            Self::Opaque => (VS_OPAQUE, FS_OPAQUE),
            Self::OpaqueIdRaw => (VS_OPAQUE_ID, FS_OPAQUE_RAW),
            Self::OpaqueSolid => (VS_OPAQUE_SOLID, FS_OPAQUE_SOLID),
            Self::Cutout => (VS_OPAQUE, FS_CUTOUT),
            Self::OpaqueMvp => (VS_OPAQUE_MVP, FS_OPAQUE),
            Self::OpaqueIdRawMvp => (VS_OPAQUE_ID_MVP, FS_OPAQUE_RAW),
            Self::OpaqueSolidMvp => (VS_OPAQUE_SOLID_MVP, FS_OPAQUE_SOLID),
            Self::CutoutMvp => (VS_OPAQUE_MVP, FS_CUTOUT),
            Self::SkinOpaque => (VS_SKIN_OPAQUE, FS_OPAQUE),
            Self::SkinCutout => (VS_SKIN_OPAQUE, FS_CUTOUT),
            Self::SkinOpaqueMvp => (VS_SKIN_OPAQUE_MVP, FS_OPAQUE),
            Self::SkinCutoutMvp => (VS_SKIN_OPAQUE_MVP, FS_CUTOUT),
            Self::Color => (VS_COLOR, FS_COLOR),
            Self::SkinColor => (VS_SKIN_COLOR, FS_COLOR),
            Self::Lit => (VS_MAIN, FS_MAIN),
            Self::SkinLit => (VS_SKIN, FS_MAIN),
            Self::LitSimple => (VS_LIT_SIMPLE, FS_LIT_SIMPLE),
            Self::LitSimpleTex => (VS_LIT_SIMPLE_TEX, FS_LIT_SIMPLE_TEX),
            Self::SkinLitSimple => (VS_SKIN_LIT_SIMPLE, FS_LIT_SIMPLE),
            Self::SkinLitSimpleTex => (VS_SKIN_LIT_SIMPLE_TEX, FS_LIT_SIMPLE_TEX),
            Self::Wire => (VS_WIRE, FS_WIRE),
            Self::SkinWire => (VS_SKIN_WIRE, FS_WIRE),
            Self::ShadowOpaque => (VS_SHADOW_OPAQUE, FS_SHADOW_OPAQUE),
            Self::ShadowAlpha => (VS_SHADOW_ALPHA, FS_SHADOW_ALPHA),
            Self::SkinShadowOpaque => (VS_SKIN_SHADOW_OPAQUE, FS_SHADOW_OPAQUE),
            Self::SkinShadowAlpha => (VS_SKIN_SHADOW_ALPHA, FS_SHADOW_ALPHA),
        }
    }
}

// Single 1x finish pass: reads 1x resolved linear scene via texelFetch and writes
// exact IEC 61966-2-1 sRGB output + studio backdrop directly to the default canvas.
const VS_FINISH: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
out vec2 v_p;
flat out float v_height;
flat out vec3 v_halo_tint;
void main() {
    // CW fullscreen triangle matches gl.front_face(GL::CW) so Finish skips CULL_FACE toggles.
    vec2 p = vec2(float(gl_VertexID & 2), float((gl_VertexID << 1) & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    vec2 uv = vec2(p.x, 1.0 - p.y);
    v_p = (uv - 0.5) * vec2(u_options.w, 1.0);
    v_height = floor(1.0 / u_options.y + 0.5);
    vec3 tint = vec3(0.092, 0.097, 0.123);
    if (u_eye.w == 1.0) { tint += vec3(0.135, 0.031, 0.004); }
    if (u_eye.w == 2.0) { tint += vec3(0.01, 0.05, 0.115); }
    v_halo_tint = tint;
}
";

const FS_FINISH: &str = r"#version 300 es
precision highp float;
uniform sampler2D u_scene;
in vec2 v_p;
flat in float v_height;
flat in vec3 v_halo_tint;
out vec4 o_color;

vec3 film_iec_srgb(vec3 x) {
    vec3 c = max(x, vec3(0.0));
    vec3 s = sqrt(c);
    vec3 hi = (-0.05298103 + s * (0.7925491 + s * (1.647134 + s * 10.45568)))
            / (1.0 + s * (0.7475353 + s * (2.182914 + s * 10.20641)));
    vec3 toe = c * (2.79836 + c * 208.6219);
    return min(mix(hi, toe, lessThanEqual(c, vec3(0.008755355))), vec3(1.0));
}

vec3 fast_iec_srgb(vec3 y) {
    vec3 c = clamp(y, vec3(0.0), vec3(1.0));
    vec3 s = sqrt(c);
    vec3 hi = (-0.04381088 + s * (1.439833 + s * 4.532972))
            / (1.0 + s * (4.54732 + s * 0.3816742));
    return min(mix(hi, c * 12.92, lessThanEqual(c, vec3(0.0031308))), vec3(1.0));
}

vec3 fast_pow_22(vec3 y) {
    vec3 c = clamp(y, vec3(0.0), vec3(1.0));
    vec3 num = (c * c) * (0.3873761 + c * (10.24101 + c * 11.98135));
    vec3 den = 1.0 + c * (13.46723 + c * 8.145621);
    return num / den;
}

vec3 bg_srgb(vec3 b) {
    vec3 lo = 0.002280797 + b * (-0.1653966 + b * 9.488153);
    vec3 hi = -0.04869594 + b * (1.262855 + b * (-0.5293629 + b * 0.456359));
    return mix(hi, lo, lessThanEqual(b, vec3(0.07272128)));
}

float fast_halo(float r2) {
    float t = 1.0 / (1.0 + r2 * (1.378952 + r2 * (0.8856908 + r2 * 0.6364759)));
    t *= t;
    return t * t;
}

void main() {
    ivec2 src_xy = ivec2(int(gl_FragCoord.x), int(v_height) - 1 - int(gl_FragCoord.y));
    vec4 data = texelFetch(u_scene, src_xy, 0);
    if (data.a <= 0.002) {
        float halo = fast_halo(dot(v_p, v_p));
        vec2 top_coord = vec2(gl_FragCoord.x, v_height - gl_FragCoord.y);
        float noise = fract(52.982 * fract(dot(top_coord, vec2(0.06711056, 0.00583715)))) - 0.5;
        vec3 backdrop = vec3(0.044, 0.046, 0.06) + v_halo_tint * halo + noise / 255.0;
        o_color = vec4(bg_srgb(backdrop), 1.0);
        return;
    }
    if (data.a >= 0.998) {
        o_color = vec4(film_iec_srgb(data.rgb), 1.0);
        return;
    }
    float halo = fast_halo(dot(v_p, v_p));
    vec2 top_coord = vec2(gl_FragCoord.x, v_height - gl_FragCoord.y);
    float noise = fract(52.982 * fract(dot(top_coord, vec2(0.06711056, 0.00583715)))) - 0.5;
    vec3 backdrop = vec3(0.044, 0.046, 0.06) + v_halo_tint * halo + noise / 255.0;
    vec3 bg_lin = fast_pow_22(backdrop);
    vec3 lin = max(data.rgb / data.a, vec3(0.0));
    vec3 body = clamp((lin * (2.51 * lin + 0.03)) / (lin * (2.43 * lin + 0.59) + 0.14), vec3(0.0), vec3(1.0)) * data.a;
    vec3 rgb = bg_lin * (1.0 - data.a) + body;
    o_color = vec4(fast_iec_srgb(rgb), 1.0);
}
";

// Projected GPU skinning via RGBA32F texelFetch bone texture (4 cols x active_joints rows).
// Identity-UV variants skip MaterialBlock UBO loads and dot products completely.
const VS_PROJECTED_SKIN1_ID: &str = r"#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D u_bone_tex;
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 11) in uvec4 a_joints;
out vec2 v_uv;
void main() {
    int b = int(a_joints.x);
    gl_Position = texelFetch(u_bone_tex, ivec2(0, b), 0) * a_pos.x
                + texelFetch(u_bone_tex, ivec2(1, b), 0) * a_pos.y
                + texelFetch(u_bone_tex, ivec2(2, b), 0) * a_pos.z
                + texelFetch(u_bone_tex, ivec2(3, b), 0);
    v_uv = a_uv;
}
";

const VS_PROJECTED_SKIN1: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
uniform highp sampler2D u_bone_tex;
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 11) in uvec4 a_joints;
out vec2 v_uv;
void main() {
    int b = int(a_joints.x);
    gl_Position = texelFetch(u_bone_tex, ivec2(0, b), 0) * a_pos.x
                + texelFetch(u_bone_tex, ivec2(1, b), 0) * a_pos.y
                + texelFetch(u_bone_tex, ivec2(2, b), 0) * a_pos.z
                + texelFetch(u_bone_tex, ivec2(3, b), 0);
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
}
";

const VS_PROJECTED_SKIN1_SOLID: &str = r"#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D u_bone_tex;
layout(location = 0) in vec3 a_pos;
layout(location = 11) in uvec4 a_joints;
void main() {
    int b = int(a_joints.x);
    gl_Position = texelFetch(u_bone_tex, ivec2(0, b), 0) * a_pos.x
                + texelFetch(u_bone_tex, ivec2(1, b), 0) * a_pos.y
                + texelFetch(u_bone_tex, ivec2(2, b), 0) * a_pos.z
                + texelFetch(u_bone_tex, ivec2(3, b), 0);
}
";

const VS_PROJECTED_SKIN4_ID: &str = r"#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D u_bone_tex;
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
out vec2 v_uv;
vec4 bone_mul(int b, vec3 p) {
    return texelFetch(u_bone_tex, ivec2(0, b), 0) * p.x
         + texelFetch(u_bone_tex, ivec2(1, b), 0) * p.y
         + texelFetch(u_bone_tex, ivec2(2, b), 0) * p.z
         + texelFetch(u_bone_tex, ivec2(3, b), 0);
}
void main() {
    vec4 clip = bone_mul(int(a_joints.x), a_pos);
    if (a_weights.y > 0.0) {
        clip = clip * a_weights.x + bone_mul(int(a_joints.y), a_pos) * a_weights.y;
        if (a_weights.z > 0.0) {
            clip += bone_mul(int(a_joints.z), a_pos) * a_weights.z;
            if (a_weights.w > 0.0) {
                clip += bone_mul(int(a_joints.w), a_pos) * a_weights.w;
            }
        }
    }
    gl_Position = clip;
    v_uv = a_uv;
}
";

const VS_PROJECTED_SKIN4: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
uniform highp sampler2D u_bone_tex;
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
out vec2 v_uv;
vec4 bone_mul(int b, vec3 p) {
    return texelFetch(u_bone_tex, ivec2(0, b), 0) * p.x
         + texelFetch(u_bone_tex, ivec2(1, b), 0) * p.y
         + texelFetch(u_bone_tex, ivec2(2, b), 0) * p.z
         + texelFetch(u_bone_tex, ivec2(3, b), 0);
}
void main() {
    vec4 clip = bone_mul(int(a_joints.x), a_pos);
    if (a_weights.y > 0.0) {
        clip = clip * a_weights.x + bone_mul(int(a_joints.y), a_pos) * a_weights.y;
        if (a_weights.z > 0.0) {
            clip += bone_mul(int(a_joints.z), a_pos) * a_weights.z;
            if (a_weights.w > 0.0) {
                clip += bone_mul(int(a_joints.w), a_pos) * a_weights.w;
            }
        }
    }
    gl_Position = clip;
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
}
";

const VS_PROJECTED_SKIN4_SOLID: &str = r"#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D u_bone_tex;
layout(location = 0) in vec3 a_pos;
layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
vec4 bone_mul(int b, vec3 p) {
    return texelFetch(u_bone_tex, ivec2(0, b), 0) * p.x
         + texelFetch(u_bone_tex, ivec2(1, b), 0) * p.y
         + texelFetch(u_bone_tex, ivec2(2, b), 0) * p.z
         + texelFetch(u_bone_tex, ivec2(3, b), 0);
}
void main() {
    vec4 clip = bone_mul(int(a_joints.x), a_pos);
    if (a_weights.y > 0.0) {
        clip = clip * a_weights.x + bone_mul(int(a_joints.y), a_pos) * a_weights.y;
        if (a_weights.z > 0.0) {
            clip += bone_mul(int(a_joints.z), a_pos) * a_weights.z;
            if (a_weights.w > 0.0) {
                clip += bone_mul(int(a_joints.w), a_pos) * a_weights.w;
            }
        }
    }
    gl_Position = clip;
}
";

// Non-projected plain unlit vertex shaders.
const VS_OPAQUE: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
out vec2 v_uv;
void main() {
    vec3 world = a_m0.xyz * a_pos.x + a_m1.xyz * a_pos.y + a_m2.xyz * a_pos.z + a_m3.xyz;
    gl_Position = u_vp[0] * world.x + u_vp[1] * world.y + u_vp[2] * world.z + u_vp[3];
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
}
";

const VS_OPAQUE_ID: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
out vec2 v_uv;
void main() {
    vec3 world = a_m0.xyz * a_pos.x + a_m1.xyz * a_pos.y + a_m2.xyz * a_pos.z + a_m3.xyz;
    gl_Position = u_vp[0] * world.x + u_vp[1] * world.y + u_vp[2] * world.z + u_vp[3];
    v_uv = a_uv;
}
";

const VS_OPAQUE_SOLID: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(location = 0) in vec3 a_pos;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
void main() {
    vec3 world = a_m0.xyz * a_pos.x + a_m1.xyz * a_pos.y + a_m2.xyz * a_pos.z + a_m3.xyz;
    gl_Position = u_vp[0] * world.x + u_vp[1] * world.y + u_vp[2] * world.z + u_vp[3];
}
";

// Pre-multiplied MVP variants (models_vbo holds gl_vp * model directly: 0-varying solid path).
const VS_OPAQUE_SOLID_MVP: &str = r"#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
void main() {
    gl_Position = a_m0 * a_pos.x + a_m1 * a_pos.y + a_m2 * a_pos.z + a_m3;
}
";

const VS_OPAQUE_ID_MVP: &str = r"#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
out vec2 v_uv;
void main() {
    gl_Position = a_m0 * a_pos.x + a_m1 * a_pos.y + a_m2 * a_pos.z + a_m3;
    v_uv = a_uv;
}
";

const VS_OPAQUE_MVP: &str = r"#version 300 es
precision highp float;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
out vec2 v_uv;
void main() {
    gl_Position = a_m0 * a_pos.x + a_m1 * a_pos.y + a_m2 * a_pos.z + a_m3;
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
}
";

const VS_SKIN_OPAQUE_MVP: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
layout(std140) uniform JointBlock {
    mat4 u_joints[256];
};
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
out vec2 v_uv;
void main() {
    vec4 p4 = vec4(a_pos, 1.0);
    vec3 posed = (u_joints[int(a_joints.x)] * p4).xyz;
    if (a_weights.y > 0.0) {
        posed = posed * a_weights.x + (u_joints[int(a_joints.y)] * p4).xyz * a_weights.y;
        if (a_weights.z > 0.0) {
            posed += (u_joints[int(a_joints.z)] * p4).xyz * a_weights.z;
            if (a_weights.w > 0.0) {
                posed += (u_joints[int(a_joints.w)] * p4).xyz * a_weights.w;
            }
        }
    }
    gl_Position = a_m0 * posed.x + a_m1 * posed.y + a_m2 * posed.z + a_m3;
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
}
";

const VS_SKIN_OPAQUE: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
layout(std140) uniform JointBlock {
    mat4 u_joints[256];
};
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
out vec2 v_uv;
void main() {
    vec4 p4 = vec4(a_pos, 1.0);
    vec3 posed = (u_joints[int(a_joints.x)] * p4).xyz;
    if (a_weights.y > 0.0) {
        posed = posed * a_weights.x + (u_joints[int(a_joints.y)] * p4).xyz * a_weights.y;
        if (a_weights.z > 0.0) {
            posed += (u_joints[int(a_joints.z)] * p4).xyz * a_weights.z;
            if (a_weights.w > 0.0) {
                posed += (u_joints[int(a_joints.w)] * p4).xyz * a_weights.w;
            }
        }
    }
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    gl_Position = u_vp * (model * vec4(posed, 1.0));
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
}
";

// Ultra-lean linear-output unlit fragment shaders (hardware SRGB8_ALPHA8 decode).
const FS_OPAQUE_RAW: &str = r"#version 300 es
precision highp float;
uniform sampler2D u_base_map;
in vec2 v_uv;
out vec4 o_color;
void main() {
    o_color = vec4(texture(u_base_map, v_uv).rgb, 1.0);
}
";

const FS_OPAQUE: &str = r"#version 300 es
precision highp float;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
uniform sampler2D u_base_map;
in vec2 v_uv;
out vec4 o_color;
void main() {
    o_color = vec4(texture(u_base_map, v_uv).rgb * u_base.rgb, 1.0);
}
";

const FS_OPAQUE_SOLID: &str = r"#version 300 es
precision highp float;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
out vec4 o_color;
void main() {
    o_color = vec4(u_base.rgb, 1.0);
}
";

const FS_CUTOUT: &str = r"#version 300 es
precision highp float;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
uniform sampler2D u_base_map;
in vec2 v_uv;
out vec4 o_color;
void main() {
    vec4 c = texture(u_base_map, v_uv);
    float alpha = u_base.a * c.a;
    if (alpha < u_options_m.z) { discard; }
    o_color = vec4(c.rgb * u_base.rgb, u_flags.y > 0.5 ? alpha : 1.0);
}
";

// General unlit shaders (vertex colors, emissive, or mirrored single-sided).
const VS_COLOR: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
out vec2 v_uv;
out vec4 v_color;
out float v_handed;
void main() {
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    gl_Position = u_vp * (model * vec4(a_pos, 1.0));
    v_uv = a_uv;
    v_color = a_color;
    v_handed = sign(dot(cross(a_m0.xyz, a_m1.xyz), a_m2.xyz));
}
";

const VS_SKIN_COLOR: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(std140) uniform JointBlock {
    mat4 u_joints[256];
};
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
out vec2 v_uv;
out vec4 v_color;
out float v_handed;
void main() {
    vec4 p4 = vec4(a_pos, 1.0);
    vec3 posed = (u_joints[int(a_joints.x)] * p4).xyz;
    if (a_weights.y > 0.0) {
        posed = posed * a_weights.x + (u_joints[int(a_joints.y)] * p4).xyz * a_weights.y;
        if (a_weights.z > 0.0) {
            posed += (u_joints[int(a_joints.z)] * p4).xyz * a_weights.z;
            if (a_weights.w > 0.0) {
                posed += (u_joints[int(a_joints.w)] * p4).xyz * a_weights.w;
            }
        }
    }
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    gl_Position = u_vp * (model * vec4(posed, 1.0));
    v_uv = a_uv;
    v_color = a_color;
    v_handed = sign(dot(cross(a_m0.xyz, a_m1.xyz), a_m2.xyz));
}
";

const FS_COLOR: &str = r"#version 300 es
precision highp float;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
uniform sampler2D u_base_map;
uniform sampler2D u_emissive_map;
in vec2 v_uv;
in vec4 v_color;
in float v_handed;
out vec4 o_color;
vec2 uv_xform(vec2 p, int i) {
    vec3 q = vec3(p, 1.0);
    return vec2(dot(u_uv_rows[i].xyz, q), dot(u_uv_rows[i + 1].xyz, q));
}
void main() {
    vec4 albedo = texture(u_base_map, uv_xform(v_uv, 0));
    float alpha = u_base.a * v_color.a * albedo.a;
    bool facing = gl_FrontFacing == (v_handed > 0.0);
    if (alpha < u_options_m.z || (!facing && u_flags.z < 0.5)) { discard; }
    vec3 glow = vec3(0.0);
    if (dot(u_emission.xyz, u_emission.xyz) > 0.0) {
        glow = u_emission.xyz * texture(u_emissive_map, uv_xform(v_uv, 6)).rgb;
    }
    o_color = vec4(albedo.rgb * u_base.rgb * v_color.rgb + glow, u_flags.y > 0.5 ? alpha : 1.0);
}
";

// Full PBR + studio IBL + shadows + Ink shaders (linear output).
const VS_MAIN: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 8) in vec4 a_nx;
layout(location = 9) in vec4 a_ny;
layout(location = 10) in vec4 a_nz;
out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;
out vec4 v_color;
out float v_handed;
void main() {
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 p = model * vec4(a_pos, 1.0);
    gl_Position = u_vp * p;
    v_world = p.xyz;
    v_normal = mat3(a_nx.xyz, a_ny.xyz, a_nz.xyz) * a_normal;
    v_uv = a_uv;
    v_color = a_color;
    v_handed = sign(dot(cross(a_m0.xyz, a_m1.xyz), a_m2.xyz));
}
";

const VS_SKIN: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(std140) uniform JointBlock {
    mat4 u_joints[256];
};
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 8) in vec4 a_nx;
layout(location = 9) in vec4 a_ny;
layout(location = 10) in vec4 a_nz;
layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;
out vec4 v_color;
out float v_handed;
vec3 safe_unit(vec3 v) { return v * inversesqrt(max(1e-22, dot(v, v))); }
void main() {
    mat4 m = u_joints[int(a_joints.x)];
    if (a_weights.y > 0.0) {
        m = m * a_weights.x + u_joints[int(a_joints.y)] * a_weights.y;
        if (a_weights.z > 0.0) {
            m += u_joints[int(a_joints.z)] * a_weights.z;
            if (a_weights.w > 0.0) {
                m += u_joints[int(a_joints.w)] * a_weights.w;
            }
        }
    }
    vec3 posed_p = (m * vec4(a_pos, 1.0)).xyz;
    vec3 sizes = max(max(abs(m[0].xyz), abs(m[1].xyz)), abs(m[2].xyz));
    float scale = max(max(sizes.x, sizes.y), sizes.z);
    float divisor = scale > 0.0 ? scale : 1.0;
    vec3 a = m[0].xyz / divisor;
    vec3 b = m[1].xyz / divisor;
    vec3 c = m[2].xyz / divisor;
    mat3 cof = mat3(cross(b, c), cross(c, a), cross(a, b));
    float det = dot(a, cof[0]);
    vec3 n = det != 0.0 ? (cof * a_normal) * sign(det) : mat3(a, b, c) * a_normal;
    float mag = max(max(abs(n.x), abs(n.y)), abs(n.z));
    vec3 posed_n = mag > 0.0 ? safe_unit(n / mag) : a_normal;

    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 p = model * vec4(posed_p, 1.0);
    gl_Position = u_vp * p;
    v_world = p.xyz;
    v_normal = mat3(a_nx.xyz, a_ny.xyz, a_nz.xyz) * posed_n;
    v_uv = a_uv;
    v_color = a_color;
    v_handed = sign(dot(cross(a_m0.xyz, a_m1.xyz), a_m2.xyz));
}
";

const FS_MAIN: &str = r"#version 300 es
precision highp float;
precision highp sampler2DShadow;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
uniform sampler2D u_base_map;
uniform sampler2D u_normal_map;
uniform sampler2D u_mr_map;
uniform sampler2D u_emissive_map;
uniform sampler2DShadow u_shadow_map;
in vec3 v_world;
in vec3 v_normal;
in vec2 v_uv;
in vec4 v_color;
in float v_handed;
out vec4 o_color;

vec2 uv_xform(vec2 p, int i) {
    vec3 q = vec3(p, 1.0);
    return vec2(dot(u_uv_rows[i].xyz, q), dot(u_uv_rows[i + 1].xyz, q));
}
vec3 safe_unit(vec3 v) { return v * inversesqrt(max(1e-22, dot(v, v))); }
float visibility(vec3 p) {
    vec3 q = (u_light_vp * vec4(p, 1.0)).xyz;
    if (abs(q.x) >= 0.998 || abs(q.y) >= 0.998 || q.z <= 0.0 || q.z >= 1.0) {
        return 1.0;
    }
    vec2 coord = q.xy * 0.5 + 0.5;
    float ref_z = q.z - 0.00055;
    float s = 0.0;
    s += texture(u_shadow_map, vec3(coord + vec2(-0.5, -0.5) / 1024.0, ref_z));
    s += texture(u_shadow_map, vec3(coord + vec2( 0.5, -0.5) / 1024.0, ref_z));
    s += texture(u_shadow_map, vec3(coord + vec2(-0.5,  0.5) / 1024.0, ref_z));
    s += texture(u_shadow_map, vec3(coord + vec2( 0.5,  0.5) / 1024.0, ref_z));
    return s * 0.25;
}
vec3 studio(vec3 r, float blur) {
    float top = smoothstep(0.68 - blur, 0.78 + blur, r.y);
    float strip = smoothstep(0.86 - blur, 0.93 + blur, -r.x) * smoothstep(-0.65, -0.44, r.y);
    float rim = smoothstep(0.72 - blur, 0.79 + blur, r.x) * smoothstep(-0.15, 0.08, -r.z);
    float z = abs(r.y + 0.38) / (0.042 + blur);
    float ht = 1.0 / (1.0 + z * (0.25 + 0.032 * z));
    ht *= ht;
    float horizon = ht * ht * 0.72;
    vec3 env = vec3(0.042, 0.048, 0.065) + vec3(0.18) * max(r.y, 0.0);
    return env + (vec3(1.45, 1.52, 1.7) * top + vec3(3.5, 2.7, 1.9) * strip +
        vec3(2.2, 2.9, 3.8) * rim + vec3(1.0, 0.6, 0.38) * horizon) * (1.0 - blur * 1.6);
}
void main() {
    vec4 albedo = texture(u_base_map, uv_xform(v_uv, 0));
    vec3 color = albedo.rgb * u_base.rgb * v_color.rgb;
    float alpha = u_base.a * v_color.a * albedo.a;
    vec3 px = dFdx(v_world);
    vec3 py = dFdy(v_world);
    vec2 tx = vec2(0.0);
    vec2 ty = vec2(0.0);
    vec3 bump = vec3(0.0, 0.0, 1.0);
    if (u_options_m.w > 0.0) {
        vec2 normal_uv = uv_xform(v_uv, 2);
        tx = dFdx(normal_uv);
        ty = dFdy(normal_uv);
        bump = texture(u_normal_map, normal_uv).xyz * 2.0 - 1.0;
    }
    vec3 glow = vec3(0.0);
    if (dot(u_emission.xyz, u_emission.xyz) > 0.0) {
        glow = u_emission.xyz * texture(u_emissive_map, uv_xform(v_uv, 6)).rgb;
    }
    vec3 view = safe_unit(u_eye.xyz - v_world);
    bool faceted = dot(v_normal, v_normal) < 1e-16;
    vec3 n = safe_unit(faceted ? cross(py, px) : v_normal);
    bool facing = gl_FrontFacing == (v_handed > 0.0);
    if (alpha < u_options_m.z || (!facing && u_flags.z < 0.5)) { discard; }
    if (u_flags.x > 0.5 && u_eye.w != 3.0) {
        o_color = vec4(color + glow, u_flags.y > 0.5 ? alpha : 1.0);
        return;
    }
    if (dot(n, view) < 0.0) { n = -n; }
    if (u_options_m.w > 0.0) {
        vec3 q = cross(py, n);
        vec3 r = cross(n, px);
        vec3 tangent = q * tx.x + r * ty.x;
        vec3 bitangent = q * tx.y + r * ty.y;
        float strength = u_emission.w * inversesqrt(max(1e-20, max(dot(tangent, tangent), dot(bitangent, bitangent))));
        n = safe_unit(n * bump.z + strength * (tangent * bump.x + bitangent * bump.y));
    }
    float rough = clamp(u_options_m.y, 0.065, 1.0);
    float metal = clamp(u_options_m.x, 0.0, 1.0);
    if (u_flags.w > 0.5) {
        vec4 mr = texture(u_mr_map, uv_xform(v_uv, 4));
        rough = clamp(mr.g * u_options_m.y, 0.065, 1.0);
        metal = clamp(mr.b * u_options_m.x, 0.0, 1.0);
    }
    vec3 l = u_sun.xyz;
    vec3 h = safe_unit(view + l);
    float nl = clamp(dot(n, l), 0.0, 1.0);
    float nv = max(0.001, clamp(dot(n, view), 0.0, 1.0));
    float nh = clamp(dot(n, h), 0.0, 1.0);
    float vh = clamp(dot(view, h), 0.0, 1.0);
    float shadow = visibility(v_world);
    float a = rough * rough;
    float den = nh * nh * (a * a - 1.0) + 1.0;
    float distribution = a * a / (3.141593 * den * den + 0.000001);
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float vis = 0.25 / (mix(nl, 1.0, k) * mix(nv, 1.0, k));
    vec3 f0 = mix(vec3(0.04), color, metal);
    float ovh = 1.0 - vh;
    float ovh2 = ovh * ovh;
    vec3 fresnel = f0 + (1.0 - f0) * (ovh2 * ovh2 * ovh);
    vec3 spec = distribution * vis * fresnel;
    float mode = u_eye.w;
    bool warm = mode == 1.0;
    bool cold = mode == 2.0;
    vec3 key = cold ? vec3(0.45, 0.68, 1.28) : (warm ? vec3(1.4, 0.5, 0.2) : vec3(1.0, 0.9, 0.78));
    vec3 sky = cold ? vec3(0.22, 0.38, 0.72) : vec3(0.54, 0.62, 0.79);
    vec3 fill = mix(vec3(0.17, 0.113, 0.105), sky, n.y * 0.5 + 0.5);
    float onv = 1.0 - nv;
    float onv2 = onv * onv;
    vec3 indirect = studio(reflect(-view, n), a * 0.38) * mix(f0, vec3(1.0), onv2 * onv2 * onv);
    float rim = (onv2 * onv) * clamp(dot(n, normalize(vec3(1.0, 1.0, -0.6))), 0.0, 1.0);
    vec3 diffuse = color * (1.0 - metal);
    vec3 result = (diffuse * (1.0 - fresnel) / 3.141593 + spec) * nl * shadow * key * 4.25
        + fill * diffuse + indirect + sky * rim * 0.6;
    if (mode == 3.0) {
        float level = smoothstep(0.34, 0.38, nl * shadow);
        float ink = smoothstep(0.08, 0.15, nv);
        result = mix(
            vec3(0.008, 0.006, 0.016),
            color * mix(vec3(0.45, 0.35, 0.55), vec3(1.2, 1.13, 0.97), level)
                + vec3(0.4) * smoothstep(0.955, 0.97, nh) * shadow
                + vec3(0.85, 0.43, 0.29) * rim,
            ink
        );
    }
    o_color = vec4(result + glow, u_flags.y > 0.5 ? alpha : 1.0);
}
";

// Fast opaque smooth PBR shaders (no discard, early-Z enabled, no dFdx/dFdy,
// no normal/mr/emissive maps, zero pow/exp, linear output).
const VS_LIT_SIMPLE: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 8) in vec4 a_nx;
layout(location = 9) in vec4 a_ny;
layout(location = 10) in vec4 a_nz;
out vec3 v_world;
out vec3 v_normal;
void main() {
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 p = model * vec4(a_pos, 1.0);
    gl_Position = u_vp * p;
    v_world = p.xyz;
    v_normal = mat3(a_nx.xyz, a_ny.xyz, a_nz.xyz) * a_normal;
}
";

const VS_LIT_SIMPLE_TEX: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 8) in vec4 a_nx;
layout(location = 9) in vec4 a_ny;
layout(location = 10) in vec4 a_nz;
out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;
void main() {
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 p = model * vec4(a_pos, 1.0);
    gl_Position = u_vp * p;
    v_world = p.xyz;
    v_normal = mat3(a_nx.xyz, a_ny.xyz, a_nz.xyz) * a_normal;
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
}
";

const VS_SKIN_LIT_SIMPLE: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(std140) uniform JointBlock {
    mat4 u_joints[256];
};
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 8) in vec4 a_nx;
layout(location = 9) in vec4 a_ny;
layout(location = 10) in vec4 a_nz;
layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
out vec3 v_world;
out vec3 v_normal;
vec3 safe_unit(vec3 v) { return v * inversesqrt(max(1e-22, dot(v, v))); }
void main() {
    mat4 m = u_joints[int(a_joints.x)];
    if (a_weights.y > 0.0) {
        m = m * a_weights.x + u_joints[int(a_joints.y)] * a_weights.y;
        if (a_weights.z > 0.0) {
            m += u_joints[int(a_joints.z)] * a_weights.z;
            if (a_weights.w > 0.0) {
                m += u_joints[int(a_joints.w)] * a_weights.w;
            }
        }
    }
    vec3 posed_p = (m * vec4(a_pos, 1.0)).xyz;
    vec3 sizes = max(max(abs(m[0].xyz), abs(m[1].xyz)), abs(m[2].xyz));
    float scale = max(max(sizes.x, sizes.y), sizes.z);
    float divisor = scale > 0.0 ? scale : 1.0;
    vec3 a = m[0].xyz / divisor;
    vec3 b = m[1].xyz / divisor;
    vec3 c = m[2].xyz / divisor;
    mat3 cof = mat3(cross(b, c), cross(c, a), cross(a, b));
    float det = dot(a, cof[0]);
    vec3 n = det != 0.0 ? (cof * a_normal) * sign(det) : mat3(a, b, c) * a_normal;
    float mag = max(max(abs(n.x), abs(n.y)), abs(n.z));
    vec3 posed_n = mag > 0.0 ? safe_unit(n / mag) : a_normal;

    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 p = model * vec4(posed_p, 1.0);
    gl_Position = u_vp * p;
    v_world = p.xyz;
    v_normal = mat3(a_nx.xyz, a_ny.xyz, a_nz.xyz) * posed_n;
}
";

const VS_SKIN_LIT_SIMPLE_TEX: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
layout(std140) uniform JointBlock {
    mat4 u_joints[256];
};
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 8) in vec4 a_nx;
layout(location = 9) in vec4 a_ny;
layout(location = 10) in vec4 a_nz;
layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;
vec3 safe_unit(vec3 v) { return v * inversesqrt(max(1e-22, dot(v, v))); }
void main() {
    mat4 m = u_joints[int(a_joints.x)];
    if (a_weights.y > 0.0) {
        m = m * a_weights.x + u_joints[int(a_joints.y)] * a_weights.y;
        if (a_weights.z > 0.0) {
            m += u_joints[int(a_joints.z)] * a_weights.z;
            if (a_weights.w > 0.0) {
                m += u_joints[int(a_joints.w)] * a_weights.w;
            }
        }
    }
    vec3 posed_p = (m * vec4(a_pos, 1.0)).xyz;
    vec3 sizes = max(max(abs(m[0].xyz), abs(m[1].xyz)), abs(m[2].xyz));
    float scale = max(max(sizes.x, sizes.y), sizes.z);
    float divisor = scale > 0.0 ? scale : 1.0;
    vec3 a = m[0].xyz / divisor;
    vec3 b = m[1].xyz / divisor;
    vec3 c = m[2].xyz / divisor;
    mat3 cof = mat3(cross(b, c), cross(c, a), cross(a, b));
    float det = dot(a, cof[0]);
    vec3 n = det != 0.0 ? (cof * a_normal) * sign(det) : mat3(a, b, c) * a_normal;
    float mag = max(max(abs(n.x), abs(n.y)), abs(n.z));
    vec3 posed_n = mag > 0.0 ? safe_unit(n / mag) : a_normal;

    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 p = model * vec4(posed_p, 1.0);
    gl_Position = u_vp * p;
    v_world = p.xyz;
    v_normal = mat3(a_nx.xyz, a_ny.xyz, a_nz.xyz) * posed_n;
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
}
";

const FS_LIT_SIMPLE: &str = r"#version 300 es
precision highp float;
precision highp sampler2DShadow;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
uniform sampler2DShadow u_shadow_map;
in vec3 v_world;
in vec3 v_normal;
out vec4 o_color;

vec3 safe_unit(vec3 v) { return v * inversesqrt(max(1e-22, dot(v, v))); }
float visibility(vec3 p) {
    vec3 q = (u_light_vp * vec4(p, 1.0)).xyz;
    if (abs(q.x) >= 0.998 || abs(q.y) >= 0.998 || q.z <= 0.0 || q.z >= 1.0) {
        return 1.0;
    }
    vec2 coord = q.xy * 0.5 + 0.5;
    float ref_z = q.z - 0.00055;
    float s = 0.0;
    s += texture(u_shadow_map, vec3(coord + vec2(-0.5, -0.5) / 1024.0, ref_z));
    s += texture(u_shadow_map, vec3(coord + vec2( 0.5, -0.5) / 1024.0, ref_z));
    s += texture(u_shadow_map, vec3(coord + vec2(-0.5,  0.5) / 1024.0, ref_z));
    s += texture(u_shadow_map, vec3(coord + vec2( 0.5,  0.5) / 1024.0, ref_z));
    return s * 0.25;
}
vec3 studio(vec3 r, float blur) {
    float top = smoothstep(0.68 - blur, 0.78 + blur, r.y);
    float strip = smoothstep(0.86 - blur, 0.93 + blur, -r.x) * smoothstep(-0.65, -0.44, r.y);
    float rim = smoothstep(0.72 - blur, 0.79 + blur, r.x) * smoothstep(-0.15, 0.08, -r.z);
    float z = abs(r.y + 0.38) / (0.042 + blur);
    float ht = 1.0 / (1.0 + z * (0.25 + 0.032 * z));
    ht *= ht;
    float horizon = ht * ht * 0.72;
    vec3 env = vec3(0.042, 0.048, 0.065) + vec3(0.18) * max(r.y, 0.0);
    return env + (vec3(1.45, 1.52, 1.7) * top + vec3(3.5, 2.7, 1.9) * strip +
        vec3(2.2, 2.9, 3.8) * rim + vec3(1.0, 0.6, 0.38) * horizon) * (1.0 - blur * 1.6);
}
void main() {
    vec3 color = u_base.rgb;
    vec3 view = safe_unit(u_eye.xyz - v_world);
    vec3 n = safe_unit(v_normal);
    if (dot(n, view) < 0.0) { n = -n; }
    float rough = clamp(u_options_m.y, 0.065, 1.0);
    float metal = clamp(u_options_m.x, 0.0, 1.0);
    vec3 l = u_sun.xyz;
    vec3 h = safe_unit(view + l);
    float nl = clamp(dot(n, l), 0.0, 1.0);
    float nv = max(0.001, clamp(dot(n, view), 0.0, 1.0));
    float nh = clamp(dot(n, h), 0.0, 1.0);
    float vh = clamp(dot(view, h), 0.0, 1.0);
    float shadow = visibility(v_world);
    float a = rough * rough;
    float den = nh * nh * (a * a - 1.0) + 1.0;
    float distribution = a * a / (3.141593 * den * den + 0.000001);
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float vis = 0.25 / (mix(nl, 1.0, k) * mix(nv, 1.0, k));
    vec3 f0 = mix(vec3(0.04), color, metal);
    float ovh = 1.0 - vh;
    float ovh2 = ovh * ovh;
    vec3 fresnel = f0 + (1.0 - f0) * (ovh2 * ovh2 * ovh);
    vec3 spec = distribution * vis * fresnel;
    float mode = u_eye.w;
    bool warm = mode == 1.0;
    bool cold = mode == 2.0;
    vec3 key = cold ? vec3(0.45, 0.68, 1.28) : (warm ? vec3(1.4, 0.5, 0.2) : vec3(1.0, 0.9, 0.78));
    vec3 sky = cold ? vec3(0.22, 0.38, 0.72) : vec3(0.54, 0.62, 0.79);
    vec3 fill = mix(vec3(0.17, 0.113, 0.105), sky, n.y * 0.5 + 0.5);
    float onv = 1.0 - nv;
    float onv2 = onv * onv;
    vec3 indirect = studio(reflect(-view, n), a * 0.38) * mix(f0, vec3(1.0), onv2 * onv2 * onv);
    float rim = (onv2 * onv) * clamp(dot(n, normalize(vec3(1.0, 1.0, -0.6))), 0.0, 1.0);
    vec3 diffuse = color * (1.0 - metal);
    vec3 result = (diffuse * (1.0 - fresnel) / 3.141593 + spec) * nl * shadow * key * 4.25
        + fill * diffuse + indirect + sky * rim * 0.6;
    o_color = vec4(result, 1.0);
}
";

const FS_LIT_SIMPLE_TEX: &str = r"#version 300 es
precision highp float;
precision highp sampler2DShadow;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
uniform sampler2D u_base_map;
uniform sampler2DShadow u_shadow_map;
in vec3 v_world;
in vec3 v_normal;
in vec2 v_uv;
out vec4 o_color;

vec3 safe_unit(vec3 v) { return v * inversesqrt(max(1e-22, dot(v, v))); }
float visibility(vec3 p) {
    vec3 q = (u_light_vp * vec4(p, 1.0)).xyz;
    if (abs(q.x) >= 0.998 || abs(q.y) >= 0.998 || q.z <= 0.0 || q.z >= 1.0) {
        return 1.0;
    }
    vec2 coord = q.xy * 0.5 + 0.5;
    float ref_z = q.z - 0.00055;
    float s = 0.0;
    s += texture(u_shadow_map, vec3(coord + vec2(-0.5, -0.5) / 1024.0, ref_z));
    s += texture(u_shadow_map, vec3(coord + vec2( 0.5, -0.5) / 1024.0, ref_z));
    s += texture(u_shadow_map, vec3(coord + vec2(-0.5,  0.5) / 1024.0, ref_z));
    s += texture(u_shadow_map, vec3(coord + vec2( 0.5,  0.5) / 1024.0, ref_z));
    return s * 0.25;
}
vec3 studio(vec3 r, float blur) {
    float top = smoothstep(0.68 - blur, 0.78 + blur, r.y);
    float strip = smoothstep(0.86 - blur, 0.93 + blur, -r.x) * smoothstep(-0.65, -0.44, r.y);
    float rim = smoothstep(0.72 - blur, 0.79 + blur, r.x) * smoothstep(-0.15, 0.08, -r.z);
    float z = abs(r.y + 0.38) / (0.042 + blur);
    float ht = 1.0 / (1.0 + z * (0.25 + 0.032 * z));
    ht *= ht;
    float horizon = ht * ht * 0.72;
    vec3 env = vec3(0.042, 0.048, 0.065) + vec3(0.18) * max(r.y, 0.0);
    return env + (vec3(1.45, 1.52, 1.7) * top + vec3(3.5, 2.7, 1.9) * strip +
        vec3(2.2, 2.9, 3.8) * rim + vec3(1.0, 0.6, 0.38) * horizon) * (1.0 - blur * 1.6);
}
void main() {
    vec3 color = texture(u_base_map, v_uv).rgb * u_base.rgb;
    vec3 view = safe_unit(u_eye.xyz - v_world);
    vec3 n = safe_unit(v_normal);
    if (dot(n, view) < 0.0) { n = -n; }
    float rough = clamp(u_options_m.y, 0.065, 1.0);
    float metal = clamp(u_options_m.x, 0.0, 1.0);
    vec3 l = u_sun.xyz;
    vec3 h = safe_unit(view + l);
    float nl = clamp(dot(n, l), 0.0, 1.0);
    float nv = max(0.001, clamp(dot(n, view), 0.0, 1.0));
    float nh = clamp(dot(n, h), 0.0, 1.0);
    float vh = clamp(dot(view, h), 0.0, 1.0);
    float shadow = visibility(v_world);
    float a = rough * rough;
    float den = nh * nh * (a * a - 1.0) + 1.0;
    float distribution = a * a / (3.141593 * den * den + 0.000001);
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float vis = 0.25 / (mix(nl, 1.0, k) * mix(nv, 1.0, k));
    vec3 f0 = mix(vec3(0.04), color, metal);
    float ovh = 1.0 - vh;
    float ovh2 = ovh * ovh;
    vec3 fresnel = f0 + (1.0 - f0) * (ovh2 * ovh2 * ovh);
    vec3 spec = distribution * vis * fresnel;
    float mode = u_eye.w;
    bool warm = mode == 1.0;
    bool cold = mode == 2.0;
    vec3 key = cold ? vec3(0.45, 0.68, 1.28) : (warm ? vec3(1.4, 0.5, 0.2) : vec3(1.0, 0.9, 0.78));
    vec3 sky = cold ? vec3(0.22, 0.38, 0.72) : vec3(0.54, 0.62, 0.79);
    vec3 fill = mix(vec3(0.17, 0.113, 0.105), sky, n.y * 0.5 + 0.5);
    float onv = 1.0 - nv;
    float onv2 = onv * onv;
    vec3 indirect = studio(reflect(-view, n), a * 0.38) * mix(f0, vec3(1.0), onv2 * onv2 * onv);
    float rim = (onv2 * onv) * clamp(dot(n, normalize(vec3(1.0, 1.0, -0.6))), 0.0, 1.0);
    vec3 diffuse = color * (1.0 - metal);
    vec3 result = (diffuse * (1.0 - fresnel) / 3.141593 + spec) * nl * shadow * key * 4.25
        + fill * diffuse + indirect + sky * rim * 0.6;
    o_color = vec4(result, 1.0);
}
";

// Wireframe shaders (linear output).
const VS_WIRE: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(location = 0) in vec3 a_pos;
layout(location = 3) in vec4 a_color;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
out vec3 v_color;
void main() {
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    gl_Position = u_vp * (model * vec4(a_pos, 1.0));
    v_color = a_color.rgb;
}
";

const VS_SKIN_WIRE: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(std140) uniform JointBlock {
    mat4 u_joints[256];
};
layout(location = 0) in vec3 a_pos;
layout(location = 3) in vec4 a_color;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
out vec3 v_color;
void main() {
    vec4 p4 = vec4(a_pos, 1.0);
    vec3 posed = (u_joints[int(a_joints.x)] * p4).xyz;
    if (a_weights.y > 0.0) {
        posed = posed * a_weights.x + (u_joints[int(a_joints.y)] * p4).xyz * a_weights.y;
        if (a_weights.z > 0.0) {
            posed += (u_joints[int(a_joints.z)] * p4).xyz * a_weights.z;
            if (a_weights.w > 0.0) {
                posed += (u_joints[int(a_joints.w)] * p4).xyz * a_weights.w;
            }
        }
    }
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    gl_Position = u_vp * (model * vec4(posed, 1.0));
    v_color = a_color.rgb;
}
";

const FS_WIRE: &str = r"#version 300 es
precision highp float;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
in vec3 v_color;
out vec4 o_color;
void main() {
    vec3 col = sqrt(max(u_base.rgb * v_color, vec3(0.0))) + vec3(0.11, 0.085, 0.045);
    o_color = vec4(col, 1.0);
}
";

// Shadow pass shaders (remap [0, 1] u_light_vp clip Z to [-1, 1] WebGL NDC).
const VS_SHADOW_OPAQUE: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(location = 0) in vec3 a_pos;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
void main() {
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 clip = u_light_vp * (model * vec4(a_pos, 1.0));
    clip.z = clip.z * 2.0 - clip.w;
    gl_Position = clip;
}
";

const VS_SHADOW_ALPHA: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
out vec2 v_uv;
out float v_alpha;
void main() {
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 clip = u_light_vp * (model * vec4(a_pos, 1.0));
    clip.z = clip.z * 2.0 - clip.w;
    gl_Position = clip;
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
    v_alpha = u_base.a * a_color.a;
}
";

const VS_SKIN_SHADOW_OPAQUE: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(std140) uniform JointBlock {
    mat4 u_joints[256];
};
layout(location = 0) in vec3 a_pos;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
void main() {
    vec4 p4 = vec4(a_pos, 1.0);
    vec3 posed = (u_joints[int(a_joints.x)] * p4).xyz;
    if (a_weights.y > 0.0) {
        posed = posed * a_weights.x + (u_joints[int(a_joints.y)] * p4).xyz * a_weights.y;
        if (a_weights.z > 0.0) {
            posed += (u_joints[int(a_joints.z)] * p4).xyz * a_weights.z;
            if (a_weights.w > 0.0) {
                posed += (u_joints[int(a_joints.w)] * p4).xyz * a_weights.w;
            }
        }
    }
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 clip = u_light_vp * (model * vec4(posed, 1.0));
    clip.z = clip.z * 2.0 - clip.w;
    gl_Position = clip;
}
";

const VS_SKIN_SHADOW_ALPHA: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
layout(std140) uniform JointBlock {
    mat4 u_joints[256];
};
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
out vec2 v_uv;
out float v_alpha;
void main() {
    vec4 p4 = vec4(a_pos, 1.0);
    vec3 posed = (u_joints[int(a_joints.x)] * p4).xyz;
    if (a_weights.y > 0.0) {
        posed = posed * a_weights.x + (u_joints[int(a_joints.y)] * p4).xyz * a_weights.y;
        if (a_weights.z > 0.0) {
            posed += (u_joints[int(a_joints.z)] * p4).xyz * a_weights.z;
            if (a_weights.w > 0.0) {
                posed += (u_joints[int(a_joints.w)] * p4).xyz * a_weights.w;
            }
        }
    }
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 clip = u_light_vp * (model * vec4(posed, 1.0));
    clip.z = clip.z * 2.0 - clip.w;
    gl_Position = clip;
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
    v_alpha = u_base.a * a_color.a;
}
";

const FS_SHADOW_OPAQUE: &str = r"#version 300 es
precision highp float;
void main() {}
";

const FS_SHADOW_ALPHA: &str = r"#version 300 es
precision highp float;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
};
uniform sampler2D u_base_map;
in vec2 v_uv;
in float v_alpha;
void main() {
    if (texture(u_base_map, v_uv).a * v_alpha < u_options_m.z) { discard; }
}
";
