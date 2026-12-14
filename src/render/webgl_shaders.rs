#![cfg_attr(not(feature = "full"), allow(dead_code))]
//! GLSL ES 3.00 shaders for the direct WebGL 2 backend.
//!
//! Geometry shaders output linear RGB into a 4x MSAA `RGBA8` renderbuffer
//! (matching `wgpu` linear MSAA resolve). A single 1x `Finish` pass applies
//! exact zero-`pow` IEC 61966-2-1 sRGB tone mapping and studio backdrop directly
//! into the default canvas framebuffer.

#[cfg(feature = "extras")]
use crate::{CompiledKslMaterial, CompiledKslPost};
use std::borrow::Cow;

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
    FinishPro = 39,
    BloomExtract = 40,
    BloomDown = 41,
    BloomUp = 42,
    ParticleBillboard = 43,
    Line = 44,
    Sprite = 45,
    MegaLit = 46,
    MegaColor = 47,
    MegaWire = 48,
    MegaShadowOpaque = 49,
    MegaShadowAlpha = 50,
    MorphLit = 51,
    MorphColor = 52,
    MorphShadowOpaque = 53,
    MorphShadowAlpha = 54,
    PointShadow = 55,
    SkinPointShadow = 56,
    MegaPointShadow = 57,
    MorphPointShadow = 58,
    Splat = 59,
    WboitLit = 60,
    WboitSkinLit = 61,
    WboitMorphLit = 62,
    WboitColor = 63,
    WboitSkinColor = 64,
    WboitMorphColor = 65,
    WboitComposite = 66,
    SkinMorphLit = 67,
    SkinMorphColor = 68,
    SkinMorphShadowOpaque = 69,
    SkinMorphShadowAlpha = 70,
    SkinMorphWboit = 71,
    SkinMorphWboitColor = 72,
    SkinMorphPointShadow = 73,
    Point = 74,
    MToonOutline = 75,
    MToonOutlineSkin = 76,
    MToonOutlineMorph = 77,
    MToonOutlineSkinMorph = 78,
}

#[cfg(not(feature = "extras"))]
include!(concat!(env!("OUT_DIR"), "/core_shaders_min.rs"));

fn inject_after_version(src: &str, prefix: &str) -> String {
    if let Some(rest) = src.strip_prefix("#version 300 es\n") {
        let mut out = String::with_capacity(src.len() + prefix.len());
        out.push_str("#version 300 es\n");
        out.push_str(prefix);
        out.push_str(rest);
        out
    } else {
        let mut out = String::with_capacity(prefix.len() + src.len());
        out.push_str(prefix);
        out.push_str(src);
        out
    }
}

#[cfg(feature = "extras")]
pub(super) const FS_SPEC_STYLIZED: u8 = 1 << 2;
pub(super) const FS_SPEC_MTOON: u8 = 1 << 3;
#[cfg(feature = "extras")]
pub(super) const FS_SPEC_AREA_LIGHTS: u8 = 1 << 4;
pub(super) const FS_SPEC_TILE_LIGHTS: u8 = 1 << 5;
#[cfg(feature = "extras")]
pub(super) const FS_SPEC_POINT_SHADOW: u8 = 1 << 6;
pub(super) const VS_SPEC_SKIN_COFACTOR: u8 = 1 << 7;
pub(super) const FS_SPEC_ALL: u8 = 0x7F;

pub(super) fn fs_spec_defines(mask: u8) -> String {
    let mut s = String::with_capacity(192);
    // Keep normal-map & physical extensions always enabled on PBR FS_MAIN (wavefront-coherent
    // uniform branches) to avoid 4x shader-compile & PSO-switch explosion per material.
    #[cfg(feature = "extras")]
    {
        s.push_str("#define KOMYO_FS_NORMAL_MAP 1\n#define KOMYO_FS_PHYS_EXT 1\n#define KOMYO_FS_LEGACY_FAST 1\n#define KOMYO_FS_FAST_PT 1\n");
        if (mask & FS_SPEC_STYLIZED) != 0 {
            s.push_str("#define KOMYO_FS_STYLIZED 1\n");
        }
        if (mask & FS_SPEC_AREA_LIGHTS) != 0 {
            s.push_str("#define KOMYO_FS_AREA_LIGHTS 1\n");
        }
        if (mask & FS_SPEC_POINT_SHADOW) != 0 {
            s.push_str("#define KOMYO_FS_POINT_SHADOW 1\n");
        }
    }
    if (mask & FS_SPEC_MTOON) != 0 {
        s.push_str("#define KOMYO_FS_MTOON 1\n");
        if (mask & FS_SPEC_ALL) != FS_SPEC_ALL {
            s.push_str("#define KOMYO_FS_MTOON_ONLY 1\n");
        }
    }
    if (mask & FS_SPEC_TILE_LIGHTS) != 0 {
        s.push_str("#define KOMYO_FS_TILE_LIGHTS 1\n");
    }
    s
}

#[cfg(feature = "extras")]
pub(super) fn build_ksl_material_sources(
    compiled: &CompiledKslMaterial,
    skinned: bool,
    wboit: bool,
) -> (String, String) {
    let vs_tpl = if skinned { VS_SKIN_KSL } else { VS_MAIN_KSL };
    let vs = vs_tpl.replace("// __KSL_VERTEX_FN__", &compiled.glsl_vertex_fn);
    let mut defines = fs_spec_defines(FS_SPEC_ALL);
    defines.push_str("#define KOMYO_KSL 1\n");
    if wboit {
        defines.push_str("#define KOMYO_WBOIT 1\n");
    }
    let fs_with_defs = inject_after_version(FS_MAIN, &defines);
    let fs_exp = expand_fs_pragmas(Cow::Owned(fs_with_defs));
    let fs = fs_exp.replace("// __KSL_FRAGMENT_FN__", &compiled.glsl_fragment_fn);
    (vs, fs)
}

#[cfg(feature = "extras")]
#[inline(never)]
fn expand_fs_pragmas(fs: Cow<'static, str>) -> Cow<'static, str> {
    if !fs.contains("#pragma komyo_") {
        return fs;
    }
    Cow::Owned(
        fs.replace("#pragma komyo_fs_ubos", GLSL_FS_UBOS)
            .replace("#pragma komyo_display_out", GLSL_DISPLAY_OUT),
    )
}

#[cfg(feature = "extras")]
#[allow(dead_code)]
pub(super) fn build_ksl_post_source(compiled: &CompiledKslPost) -> String {
    let with_def = inject_after_version(FS_FINISH_PRO, "#define KOMYO_KSL_POST 1\n");
    with_def.replace("// __KSL_POST_FN__", &compiled.glsl_post_fn)
}

impl ProgramKind {
    pub const COUNT: usize = 79;

    #[must_use]
    pub const fn uses_fs_main(self) -> bool {
        matches!(
            self,
            Self::Lit
                | Self::SkinLit
                | Self::MegaLit
                | Self::MorphLit
                | Self::SkinMorphLit
                | Self::WboitLit
                | Self::WboitSkinLit
                | Self::WboitMorphLit
                | Self::SkinMorphWboit
                | Self::MToonOutline
                | Self::MToonOutlineSkin
                | Self::MToonOutlineMorph
                | Self::MToonOutlineSkinMorph
        )
    }

    #[must_use]
    pub const fn uses_skin_normal(self) -> bool {
        matches!(
            self,
            Self::SkinLit
                | Self::SkinLitSimple
                | Self::SkinLitSimpleTex
                | Self::WboitSkinLit
                | Self::SkinMorphLit
                | Self::SkinMorphWboit
                | Self::MToonOutlineSkin
                | Self::MToonOutlineSkinMorph
        )
    }

    pub fn sources_with_spec(self, spec_mask: u8) -> (Cow<'static, str>, Cow<'static, str>) {
        let (mut vs, mut fs) = self.sources();
        if self.uses_skin_normal() && (spec_mask & VS_SPEC_SKIN_COFACTOR) != 0 {
            vs = Cow::Owned(inject_after_version(&vs, "#define KOMYO_SKIN_COFACTOR 1\n"));
        }
        if self.uses_fs_main() {
            let defs = fs_spec_defines(spec_mask & FS_SPEC_ALL);
            if !defs.is_empty() {
                fs = Cow::Owned(inject_after_version(&fs, &defs));
            }
        }
        (vs, fs)
    }

    #[must_use]
    #[allow(dead_code)]
    pub const fn needs_joint_block(self) -> bool {
        matches!(
            self,
            Self::SkinOpaque
                | Self::SkinCutout
                | Self::SkinOpaqueMvp
                | Self::SkinCutoutMvp
                | Self::SkinColor
                | Self::SkinLit
                | Self::SkinLitSimple
                | Self::SkinLitSimpleTex
                | Self::SkinWire
                | Self::SkinShadowOpaque
                | Self::SkinShadowAlpha
                | Self::SkinPointShadow
                | Self::WboitSkinLit
                | Self::WboitSkinColor
                | Self::SkinMorphLit
                | Self::SkinMorphColor
                | Self::SkinMorphShadowOpaque
                | Self::SkinMorphShadowAlpha
                | Self::SkinMorphWboit
                | Self::SkinMorphWboitColor
                | Self::SkinMorphPointShadow
                | Self::MToonOutlineSkin
                | Self::MToonOutlineSkinMorph
        )
    }

    #[must_use]
    #[allow(dead_code)]
    pub const fn needs_morph(self) -> bool {
        matches!(
            self,
            Self::MorphLit
                | Self::MorphColor
                | Self::MorphShadowOpaque
                | Self::MorphShadowAlpha
                | Self::MorphPointShadow
                | Self::WboitMorphLit
                | Self::WboitMorphColor
                | Self::SkinMorphLit
                | Self::SkinMorphColor
                | Self::SkinMorphShadowOpaque
                | Self::SkinMorphShadowAlpha
                | Self::SkinMorphWboit
                | Self::SkinMorphWboitColor
                | Self::SkinMorphPointShadow
                | Self::MToonOutlineMorph
                | Self::MToonOutlineSkinMorph
        )
    }

    #[cfg(feature = "extras")]
    #[allow(clippy::too_many_lines)]
    pub fn sources(self) -> (Cow<'static, str>, Cow<'static, str>) {
        let (vs, fs) = match self {
            Self::Finish => (Cow::Borrowed(VS_FINISH), Cow::Borrowed(FS_FINISH)),
            Self::ProjectSkin1IdRaw => (
                Cow::Borrowed(VS_PROJECTED_SKIN1_ID),
                Cow::Borrowed(FS_OPAQUE_RAW),
            ),
            Self::ProjectSkin1IdOpaque => (
                Cow::Borrowed(VS_PROJECTED_SKIN1_ID),
                Cow::Borrowed(FS_OPAQUE),
            ),
            Self::ProjectSkin1IdCutout => (
                Cow::Borrowed(VS_PROJECTED_SKIN1_ID),
                Cow::Borrowed(FS_CUTOUT),
            ),
            Self::ProjectSkin1Opaque => {
                (Cow::Borrowed(VS_PROJECTED_SKIN1), Cow::Borrowed(FS_OPAQUE))
            }
            Self::ProjectSkin1Solid => (
                Cow::Borrowed(VS_PROJECTED_SKIN1_SOLID),
                Cow::Borrowed(FS_OPAQUE_SOLID),
            ),
            Self::ProjectSkin1Cutout => {
                (Cow::Borrowed(VS_PROJECTED_SKIN1), Cow::Borrowed(FS_CUTOUT))
            }
            Self::ProjectSkin4IdRaw => (
                Cow::Borrowed(VS_PROJECTED_SKIN4_ID),
                Cow::Borrowed(FS_OPAQUE_RAW),
            ),
            Self::ProjectSkin4IdOpaque => (
                Cow::Borrowed(VS_PROJECTED_SKIN4_ID),
                Cow::Borrowed(FS_OPAQUE),
            ),
            Self::ProjectSkin4IdCutout => (
                Cow::Borrowed(VS_PROJECTED_SKIN4_ID),
                Cow::Borrowed(FS_CUTOUT),
            ),
            Self::ProjectSkin4Opaque => {
                (Cow::Borrowed(VS_PROJECTED_SKIN4), Cow::Borrowed(FS_OPAQUE))
            }
            Self::ProjectSkin4Solid => (
                Cow::Borrowed(VS_PROJECTED_SKIN4_SOLID),
                Cow::Borrowed(FS_OPAQUE_SOLID),
            ),
            Self::ProjectSkin4Cutout => {
                (Cow::Borrowed(VS_PROJECTED_SKIN4), Cow::Borrowed(FS_CUTOUT))
            }
            Self::Opaque => (Cow::Borrowed(VS_OPAQUE), Cow::Borrowed(FS_OPAQUE)),
            Self::OpaqueIdRaw => (Cow::Borrowed(VS_OPAQUE_ID), Cow::Borrowed(FS_OPAQUE_RAW)),
            Self::OpaqueSolid => (
                Cow::Borrowed(VS_OPAQUE_SOLID),
                Cow::Borrowed(FS_OPAQUE_SOLID),
            ),
            Self::Cutout => (Cow::Borrowed(VS_OPAQUE), Cow::Borrowed(FS_CUTOUT)),
            Self::OpaqueMvp => (Cow::Borrowed(VS_OPAQUE_MVP), Cow::Borrowed(FS_OPAQUE)),
            Self::OpaqueIdRawMvp => (
                Cow::Borrowed(VS_OPAQUE_ID_MVP),
                Cow::Borrowed(FS_OPAQUE_RAW),
            ),
            Self::OpaqueSolidMvp => (
                Cow::Borrowed(VS_OPAQUE_SOLID_MVP),
                Cow::Borrowed(FS_OPAQUE_SOLID),
            ),
            Self::CutoutMvp => (Cow::Borrowed(VS_OPAQUE_MVP), Cow::Borrowed(FS_CUTOUT)),
            Self::SkinOpaque => (Cow::Borrowed(VS_SKIN_OPAQUE), Cow::Borrowed(FS_OPAQUE)),
            Self::SkinCutout => (Cow::Borrowed(VS_SKIN_OPAQUE), Cow::Borrowed(FS_CUTOUT)),
            Self::SkinOpaqueMvp => (Cow::Borrowed(VS_SKIN_OPAQUE_MVP), Cow::Borrowed(FS_OPAQUE)),
            Self::SkinCutoutMvp => (Cow::Borrowed(VS_SKIN_OPAQUE_MVP), Cow::Borrowed(FS_CUTOUT)),
            Self::Color => (Cow::Borrowed(VS_COLOR), Cow::Borrowed(FS_COLOR)),
            Self::SkinColor => (Cow::Borrowed(VS_SKIN_COLOR), Cow::Borrowed(FS_COLOR)),
            Self::Lit => (Cow::Borrowed(VS_MAIN), Cow::Borrowed(FS_MAIN)),
            Self::SkinLit => (Cow::Borrowed(VS_SKIN), Cow::Borrowed(FS_MAIN)),
            Self::LitSimple => (Cow::Borrowed(VS_LIT_SIMPLE), Cow::Borrowed(FS_LIT_SIMPLE)),
            Self::LitSimpleTex => (
                Cow::Borrowed(VS_LIT_SIMPLE_TEX),
                Cow::Borrowed(FS_LIT_SIMPLE_TEX),
            ),
            Self::SkinLitSimple => (
                Cow::Borrowed(VS_SKIN_LIT_SIMPLE),
                Cow::Borrowed(FS_LIT_SIMPLE),
            ),
            Self::SkinLitSimpleTex => (
                Cow::Borrowed(VS_SKIN_LIT_SIMPLE_TEX),
                Cow::Borrowed(FS_LIT_SIMPLE_TEX),
            ),
            Self::Wire => (Cow::Borrowed(VS_WIRE), Cow::Borrowed(FS_WIRE)),
            Self::SkinWire => (Cow::Borrowed(VS_SKIN_WIRE), Cow::Borrowed(FS_WIRE)),
            Self::ShadowOpaque => (
                Cow::Borrowed(VS_SHADOW_OPAQUE),
                Cow::Borrowed(FS_SHADOW_OPAQUE),
            ),
            Self::ShadowAlpha => (
                Cow::Borrowed(VS_SHADOW_ALPHA),
                Cow::Borrowed(FS_SHADOW_ALPHA),
            ),
            Self::SkinShadowOpaque => (
                Cow::Borrowed(VS_SKIN_SHADOW_OPAQUE),
                Cow::Borrowed(FS_SHADOW_OPAQUE),
            ),
            Self::SkinShadowAlpha => (
                Cow::Borrowed(VS_SKIN_SHADOW_ALPHA),
                Cow::Borrowed(FS_SHADOW_ALPHA),
            ),
            Self::FinishPro => (Cow::Borrowed(VS_FINISH_PRO), Cow::Borrowed(FS_FINISH_PRO)),
            Self::BloomExtract => (
                Cow::Borrowed(VS_FULLSCREEN),
                Cow::Borrowed(FS_BLOOM_EXTRACT),
            ),
            Self::BloomDown => (Cow::Borrowed(VS_FULLSCREEN), Cow::Borrowed(FS_BLOOM_DOWN)),
            Self::BloomUp => (Cow::Borrowed(VS_FULLSCREEN), Cow::Borrowed(FS_BLOOM_UP)),
            #[cfg(feature = "extras")]
            Self::ParticleBillboard => (
                Cow::Borrowed(VS_PARTICLE_BILLBOARD),
                Cow::Borrowed(FS_PARTICLE_BILLBOARD),
            ),
            Self::Line => (Cow::Borrowed(VS_LINE), Cow::Borrowed(FS_LINE)),
            Self::Sprite => (Cow::Borrowed(VS_SPRITE), Cow::Borrowed(FS_SPRITE)),
            Self::Point => (Cow::Borrowed(VS_POINT), Cow::Borrowed(FS_POINT)),
            #[cfg(not(feature = "extras"))]
            Self::ParticleBillboard => (Cow::Borrowed(VS_FINISH), Cow::Borrowed(FS_FINISH)),
            Self::MegaLit => (Cow::Borrowed(VS_MEGA_LIT), Cow::Borrowed(FS_MAIN)),
            Self::MegaColor => (Cow::Borrowed(VS_MEGA_COLOR), Cow::Borrowed(FS_COLOR)),
            Self::MegaWire => (Cow::Borrowed(VS_MEGA_WIRE), Cow::Borrowed(FS_WIRE)),
            Self::MegaShadowOpaque => (
                Cow::Borrowed(VS_MEGA_SHADOW_OPAQUE),
                Cow::Borrowed(FS_SHADOW_OPAQUE),
            ),
            Self::MegaShadowAlpha => (
                Cow::Borrowed(VS_MEGA_SHADOW_ALPHA),
                Cow::Borrowed(FS_SHADOW_ALPHA),
            ),
            Self::MorphLit => (Cow::Borrowed(VS_MORPH_LIT), Cow::Borrowed(FS_MAIN)),
            Self::MorphColor => (Cow::Borrowed(VS_MORPH_COLOR), Cow::Borrowed(FS_COLOR)),
            Self::MorphShadowOpaque => (
                Cow::Borrowed(VS_MORPH_SHADOW_OPAQUE),
                Cow::Borrowed(FS_SHADOW_OPAQUE),
            ),
            Self::MorphShadowAlpha => (
                Cow::Borrowed(VS_MORPH_SHADOW_ALPHA),
                Cow::Borrowed(FS_SHADOW_ALPHA),
            ),
            Self::PointShadow => (
                Cow::Borrowed(VS_POINT_SHADOW),
                Cow::Borrowed(FS_POINT_SHADOW),
            ),
            Self::SkinPointShadow => (
                Cow::Borrowed(VS_SKIN_POINT_SHADOW),
                Cow::Borrowed(FS_POINT_SHADOW),
            ),
            Self::MegaPointShadow => (
                Cow::Borrowed(VS_MEGA_POINT_SHADOW),
                Cow::Borrowed(FS_POINT_SHADOW),
            ),
            Self::MorphPointShadow => (
                Cow::Borrowed(VS_MORPH_POINT_SHADOW),
                Cow::Borrowed(FS_POINT_SHADOW),
            ),
            #[cfg(feature = "extras")]
            Self::Splat => (Cow::Borrowed(VS_SPLAT), Cow::Borrowed(FS_SPLAT)),
            #[cfg(not(feature = "extras"))]
            Self::Splat => (Cow::Borrowed(VS_FINISH), Cow::Borrowed(FS_FINISH)),
            Self::WboitLit => (
                Cow::Borrowed(VS_MAIN),
                Cow::Owned(inject_after_version(FS_MAIN, "#define KOMYO_WBOIT 1\n")),
            ),
            Self::WboitSkinLit => (
                Cow::Borrowed(VS_SKIN),
                Cow::Owned(inject_after_version(FS_MAIN, "#define KOMYO_WBOIT 1\n")),
            ),
            Self::WboitMorphLit => (
                Cow::Borrowed(VS_MORPH_LIT),
                Cow::Owned(inject_after_version(FS_MAIN, "#define KOMYO_WBOIT 1\n")),
            ),
            Self::WboitColor => (
                Cow::Borrowed(VS_COLOR),
                Cow::Owned(inject_after_version(FS_COLOR, "#define KOMYO_WBOIT 1\n")),
            ),
            Self::WboitSkinColor => (
                Cow::Borrowed(VS_SKIN_COLOR),
                Cow::Owned(inject_after_version(FS_COLOR, "#define KOMYO_WBOIT 1\n")),
            ),
            Self::WboitMorphColor => (
                Cow::Borrowed(VS_MORPH_COLOR),
                Cow::Owned(inject_after_version(FS_COLOR, "#define KOMYO_WBOIT 1\n")),
            ),
            Self::WboitComposite => (
                Cow::Borrowed(VS_FULLSCREEN),
                Cow::Borrowed(FS_WBOIT_COMPOSITE),
            ),
            Self::SkinMorphLit => (Cow::Borrowed(VS_SKIN_MORPH), Cow::Borrowed(FS_MAIN)),
            Self::SkinMorphColor => (Cow::Borrowed(VS_SKIN_MORPH_COLOR), Cow::Borrowed(FS_COLOR)),
            Self::SkinMorphShadowOpaque => (
                Cow::Borrowed(VS_SKIN_MORPH_SHADOW_OPAQUE),
                Cow::Borrowed(FS_SHADOW_OPAQUE),
            ),
            Self::SkinMorphShadowAlpha => (
                Cow::Borrowed(VS_SKIN_MORPH_SHADOW_ALPHA),
                Cow::Borrowed(FS_SHADOW_ALPHA),
            ),
            Self::SkinMorphWboit => (
                Cow::Borrowed(VS_SKIN_MORPH),
                Cow::Owned(inject_after_version(FS_MAIN, "#define KOMYO_WBOIT 1\n")),
            ),
            Self::SkinMorphWboitColor => (
                Cow::Borrowed(VS_SKIN_MORPH_COLOR),
                Cow::Owned(inject_after_version(FS_COLOR, "#define KOMYO_WBOIT 1\n")),
            ),
            Self::SkinMorphPointShadow => (
                Cow::Borrowed(VS_SKIN_MORPH_POINT_SHADOW),
                Cow::Borrowed(FS_POINT_SHADOW),
            ),
            Self::MToonOutline => (
                Cow::Owned(inject_after_version(
                    VS_MAIN,
                    "#define KOMYO_MTOON_OUTLINE 1\n",
                )),
                Cow::Owned(inject_after_version(
                    FS_MAIN,
                    "#define KOMYO_MTOON_OUTLINE 1\n",
                )),
            ),
            Self::MToonOutlineSkin => (
                Cow::Owned(inject_after_version(
                    VS_SKIN,
                    "#define KOMYO_MTOON_OUTLINE 1\n",
                )),
                Cow::Owned(inject_after_version(
                    FS_MAIN,
                    "#define KOMYO_MTOON_OUTLINE 1\n",
                )),
            ),
            Self::MToonOutlineMorph => (
                Cow::Owned(inject_after_version(
                    VS_MORPH_LIT,
                    "#define KOMYO_MTOON_OUTLINE 1\n",
                )),
                Cow::Owned(inject_after_version(
                    FS_MAIN,
                    "#define KOMYO_MTOON_OUTLINE 1\n",
                )),
            ),
            Self::MToonOutlineSkinMorph => (
                Cow::Owned(inject_after_version(
                    VS_SKIN_MORPH,
                    "#define KOMYO_MTOON_OUTLINE 1\n",
                )),
                Cow::Owned(inject_after_version(
                    FS_MAIN,
                    "#define KOMYO_MTOON_OUTLINE 1\n",
                )),
            ),
        };
        (vs, expand_fs_pragmas(fs))
    }

    #[cfg(not(feature = "extras"))]
    pub fn sources(self) -> (Cow<'static, str>, Cow<'static, str>) {
        // Bit flags: 1=LIT 2=COLOR 4=SHADOW 8=SHADOW_ALPHA 16=POINT_SHADOW 32=SKIN 64=MORPH 128=OUTLINE
        let (flags, fs): (u8, &'static str) = match self {
            Self::Line => return (Cow::Borrowed(VS_LINE), Cow::Borrowed(FS_LINE)),
            Self::Sprite => return (Cow::Borrowed(VS_SPRITE), Cow::Borrowed(FS_SPRITE)),
            Self::Point => return (Cow::Borrowed(VS_POINT), Cow::Borrowed(FS_POINT)),
            Self::Color => (2, FS_COLOR),
            Self::SkinColor => (2 | 32, FS_COLOR),
            Self::MorphColor => (2 | 64, FS_COLOR),
            Self::SkinMorphColor => (2 | 32 | 64, FS_COLOR),
            Self::Lit => (1, FS_MAIN),
            Self::SkinLit => (1 | 32, FS_MAIN),
            Self::MorphLit => (1 | 64, FS_MAIN),
            Self::SkinMorphLit => (1 | 32 | 64, FS_MAIN),
            Self::ShadowOpaque => (4, FS_SHADOW_OPAQUE),
            Self::SkinShadowOpaque => (4 | 32, FS_SHADOW_OPAQUE),
            Self::MorphShadowOpaque => (4 | 64, FS_SHADOW_OPAQUE),
            Self::SkinMorphShadowOpaque => (4 | 32 | 64, FS_SHADOW_OPAQUE),
            Self::ShadowAlpha => (4 | 8, FS_SHADOW_ALPHA),
            Self::SkinShadowAlpha => (4 | 8 | 32, FS_SHADOW_ALPHA),
            Self::MorphShadowAlpha => (4 | 8 | 64, FS_SHADOW_ALPHA),
            Self::SkinMorphShadowAlpha => (4 | 8 | 32 | 64, FS_SHADOW_ALPHA),
            Self::MToonOutline => (1 | 128, FS_MAIN),
            Self::MToonOutlineSkin => (1 | 32 | 128, FS_MAIN),
            Self::MToonOutlineMorph => (1 | 64 | 128, FS_MAIN),
            Self::MToonOutlineSkinMorph => (1 | 32 | 64 | 128, FS_MAIN),
            _ => return (Cow::Borrowed(VS_FINISH), Cow::Borrowed(FS_FINISH)),
        };
        #[allow(clippy::items_after_statements)]
        const DEFS: [(u8, &str); 8] = [
            (1, "#define KOMYO_LIT 1\n"),
            (2, "#define KOMYO_COLOR 1\n"),
            (4, "#define KOMYO_SHADOW 1\n"),
            (8, "#define KOMYO_SHADOW_ALPHA 1\n"),
            (16, "#define KOMYO_POINT_SHADOW 1\n"),
            (32, "#define KOMYO_SKIN 1\n"),
            (64, "#define KOMYO_MORPH 1\n"),
            (128, "#define KOMYO_MTOON_OUTLINE 1\n"),
        ];
        let mut d = String::with_capacity(96);
        for (bit, def) in DEFS {
            if (flags & bit) != 0 {
                d.push_str(def);
            }
        }
        let vs = Cow::Owned(inject_after_version(VS_CORE_UBER, &d));
        let fs_out = if (flags & 128) != 0 {
            Cow::Owned(inject_after_version(fs, "#define KOMYO_MTOON_OUTLINE 1\n"))
        } else {
            Cow::Borrowed(fs)
        };
        (vs, fs_out)
    }
}

// Source template minified at build time into `core_shaders_min.rs` for `not(feature = "extras")`.
#[cfg(any())]
const VS_CORE_UBER: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform FrameBlock{mat4 u_vp;mat4 u_light_vp;vec4 u_eye;vec4 u_sun;vec4 u_options;};
#ifdef KOMYO_SKIN
layout(std140) uniform JointBlock{vec4 u_joints[768];};
#endif
#if defined(KOMYO_MTOON_OUTLINE) || defined(KOMYO_SHADOW_ALPHA)
layout(std140) uniform MaterialBlock{vec4 u_base;vec4 u_emission;vec4 u_options_m;vec4 u_flags;vec4 u_uv_rows[8];vec4 u_phys0;vec4 u_phys1;vec4 u_phys2;vec4 u_occ_uv[2];vec4 u_phys3;vec4 u_phys4;vec4 u_phys5;vec4 u_stylized;vec4 u_custom_p0;vec4 u_custom_p1;};
#endif
#ifdef KOMYO_POINT_SHADOW
layout(std140) uniform LightsBlock{vec4 u_light_meta;vec4 u_ambient_sky;vec4 u_ambient_gnd;vec4 u_fog_color;vec4 u_fog_params;vec4 u_sky_color;vec4 u_sun_dir;vec4 u_post_params;vec4 u_post_extra;vec4 u_ssao_dof;vec4 u_grade_dof;vec4 u_hdr_env_params;vec4 u_clip_planes[4];vec4 u_clip_shadow;vec4 u_point_shadow_pos;vec4 u_point_shadow_cfg;vec4 u_csm_splits;mat4 u_csm_vp[3];vec4 u_sh9[9];};
uniform float u_hemi_sign;
#endif
#ifdef KOMYO_MORPH
uniform highp sampler2D u_morph_tex;
uniform vec4 u_morph_pairs[16];
uniform ivec4 u_morph_info;
#endif
layout(location=0) in vec3 a_pos;
#ifdef KOMYO_LIT
layout(location=1) in vec3 a_normal;
layout(location=8) in vec4 a_nx;
layout(location=9) in vec4 a_ny;
layout(location=10) in vec4 a_nz;
#endif
#if defined(KOMYO_LIT) || defined(KOMYO_COLOR) || defined(KOMYO_SHADOW_ALPHA)
layout(location=2) in vec2 a_uv;
layout(location=3) in vec4 a_color;
#endif
layout(location=4) in vec4 a_m0;
layout(location=5) in vec4 a_m1;
layout(location=6) in vec4 a_m2;
layout(location=7) in vec4 a_m3;
#ifdef KOMYO_SKIN
layout(location=11) in uvec4 a_joints;
layout(location=12) in vec4 a_weights;
#endif
#if defined(KOMYO_LIT) || defined(KOMYO_COLOR)
out vec3 v_world;out vec2 v_uv;out vec4 v_color;out float v_handed;
#ifdef KOMYO_LIT
out vec3 v_normal;
#endif
invariant gl_Position;
#elif defined(KOMYO_SHADOW_ALPHA)
out vec3 v_world;out vec2 v_uv;out float v_alpha;
#elif defined(KOMYO_POINT_SHADOW)
out vec3 v_world;out vec3 v_rel;out float v_hemi_z;
#endif
#ifdef KOMYO_LIT
vec3 safe_unit(vec3 v){return v*inversesqrt(max(1e-22,dot(v,v)));}
#endif
void main(){
vec3 pos=a_pos;
#ifdef KOMYO_LIT
vec3 norm=a_normal;
#endif
#ifdef KOMYO_MORPH
int vc=u_morph_info.x,an=u_morph_info.y,st=u_morph_info.w;
#ifdef KOMYO_LIT
int hn=u_morph_info.z;
#endif
for(int p=0;p<32;p++){if(p>=an)break;vec4 pr=u_morph_pairs[p>>1];int tid=int((p&1)==0?pr.x:pr.z);float w=(p&1)==0?pr.y:pr.w;int idx=(tid*vc+gl_VertexID)*st;pos+=texelFetch(u_morph_tex,ivec2(idx&1023,idx>>10),0).xyz*w;
#ifdef KOMYO_LIT
if(hn>0){int ni=idx+1;norm+=texelFetch(u_morph_tex,ivec2(ni&1023,ni>>10),0).xyz*w;}
#endif
}
#ifdef KOMYO_LIT
if(hn>0)norm=dot(norm,norm)>1e-12?safe_unit(norm):a_normal;
#endif
#endif
#ifdef KOMYO_SKIN
int j0=int(a_joints.x)*3;vec4 r0=u_joints[j0],r1=u_joints[j0+1],r2=u_joints[j0+2];
if(a_weights.y>0.0){int j1=int(a_joints.y)*3;r0=r0*a_weights.x+u_joints[j1]*a_weights.y;r1=r1*a_weights.x+u_joints[j1+1]*a_weights.y;r2=r2*a_weights.x+u_joints[j1+2]*a_weights.y;if(a_weights.z>0.0){int j2=int(a_joints.z)*3;r0+=u_joints[j2]*a_weights.z;r1+=u_joints[j2+1]*a_weights.z;r2+=u_joints[j2+2]*a_weights.z;if(a_weights.w>0.0){int j3=int(a_joints.w)*3;r0+=u_joints[j3]*a_weights.w;r1+=u_joints[j3+1]*a_weights.w;r2+=u_joints[j3+2]*a_weights.w;}}}
vec4 p4=vec4(pos,1.0);vec3 posed_p=vec3(dot(r0,p4),dot(r1,p4),dot(r2,p4));
#ifdef KOMYO_LIT
#ifdef KOMYO_SKIN_COFACTOR
vec3 ca=vec3(r0.x,r1.x,r2.x),cb=vec3(r0.y,r1.y,r2.y),cc=vec3(r0.z,r1.z,r2.z);vec3 sz=max(max(abs(ca),abs(cb)),abs(cc));float sc=max(max(sz.x,sz.y),sz.z);float dv=sc>0.0?sc:1.0;ca/=dv;cb/=dv;cc/=dv;mat3 cof=mat3(cross(cb,cc),cross(cc,ca),cross(ca,cb));float dt=dot(ca,cof[0]);vec3 nn=dt!=0.0?(cof*norm)*sign(dt):mat3(ca,cb,cc)*norm;float mg=max(max(abs(nn.x),abs(nn.y)),abs(nn.z));vec3 posed_n=mg>0.0?safe_unit(nn/mg):norm;
#else
vec3 nn=vec3(dot(r0.xyz,norm),dot(r1.xyz,norm),dot(r2.xyz,norm));vec3 posed_n=dot(nn,nn)>1e-18?safe_unit(nn):norm;
#endif
#endif
#else
vec3 posed_p=pos;
#ifdef KOMYO_LIT
vec3 posed_n=norm;
#endif
#endif
mat4 model=mat4(a_m0,a_m1,a_m2,a_m3);
vec4 wp=model*vec4(posed_p,1.0);
#ifdef KOMYO_LIT
vec3 wn=mat3(a_nx.xyz,a_ny.xyz,a_nz.xyz)*posed_n;
#ifdef KOMYO_MTOON_OUTLINE
float wl=length(wn);if(wl>1e-6)wp.xyz+=(wn/wl)*u_phys4.w;
#endif
gl_Position=u_vp*wp;v_world=wp.xyz;v_normal=wn;v_uv=a_uv;v_color=a_color;v_handed=sign(dot(cross(a_m0.xyz,a_m1.xyz),a_m2.xyz));
#elif defined(KOMYO_COLOR)
gl_Position=u_vp*wp;v_world=wp.xyz;v_uv=a_uv;v_color=a_color;v_handed=sign(dot(cross(a_m0.xyz,a_m1.xyz),a_m2.xyz));
#elif defined(KOMYO_SHADOW)
vec4 cl=u_light_vp*wp;cl.z=cl.z*2.0-cl.w;gl_Position=cl;
#ifdef KOMYO_SHADOW_ALPHA
v_world=wp.xyz;vec3 q=vec3(a_uv,1.0);v_uv=vec2(dot(u_uv_rows[0].xyz,q),dot(u_uv_rows[1].xyz,q));v_alpha=u_base.a*a_color.a;
#endif
#elif defined(KOMYO_POINT_SHADOW)
vec3 rel=wp.xyz-u_point_shadow_pos.xyz;vec3 pp=vec3(rel.x,rel.y,rel.z*u_hemi_sign);float ln=length(pp);vec3 dr=pp/max(ln,1e-5);float dn=dr.z+1.0;vec2 pa=dn>0.05?(dr.xy/dn):(normalize(dr.xy+vec2(1e-5,0.0))*20.0);float d01=clamp(ln/max(u_point_shadow_cfg.x,0.5),0.0,1.0);gl_Position=vec4(pa*0.98,d01*2.0-1.0,1.0);v_world=wp.xyz;v_rel=rel;v_hemi_z=pp.z;
#endif
}
";

// Single 1x finish pass: reads 1x resolved linear scene via texelFetch and writes
// exact IEC 61966-2-1 sRGB output + studio backdrop directly to the default canvas.
#[cfg(feature = "extras")]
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

#[cfg(feature = "extras")]
const FS_FINISH: &str = r"#version 300 es
precision highp float;
layout(std140) uniform LightsBlock {
    vec4 _p[4];
    vec4 u_fog_params;
    vec4 u_sky_color;
    vec4 u_sun_dir;
};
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
    bool solid_sky = u_fog_params.w > 3.5;
    bool no_tm = u_sun_dir.w > 3.5;
    if (data.a <= 0.002) {
        if (solid_sky) {
            o_color = vec4(fast_iec_srgb(u_sky_color.rgb), 1.0);
            return;
        }
        float halo = fast_halo(dot(v_p, v_p));
        vec2 top_coord = vec2(gl_FragCoord.x, v_height - gl_FragCoord.y);
        float noise = fract(52.982 * fract(dot(top_coord, vec2(0.06711056, 0.00583715)))) - 0.5;
        vec3 backdrop = vec3(0.044, 0.046, 0.06) + v_halo_tint * halo + noise / 255.0;
        o_color = vec4(bg_srgb(backdrop), 1.0);
        return;
    }
    if (data.a >= 0.998) {
        if (no_tm) {
            o_color = vec4(fast_iec_srgb(clamp(data.rgb * u_sky_color.w, vec3(0.0), vec3(1.0))), 1.0);
            return;
        }
        o_color = vec4(film_iec_srgb(data.rgb * u_sky_color.w), 1.0);
        return;
    }
    vec3 bg_lin;
    if (solid_sky) {
        bg_lin = max(u_sky_color.rgb, vec3(0.0));
    } else {
        float halo = fast_halo(dot(v_p, v_p));
        vec2 top_coord = vec2(gl_FragCoord.x, v_height - gl_FragCoord.y);
        float noise = fract(52.982 * fract(dot(top_coord, vec2(0.06711056, 0.00583715)))) - 0.5;
        vec3 backdrop = vec3(0.044, 0.046, 0.06) + v_halo_tint * halo + noise / 255.0;
        bg_lin = fast_pow_22(backdrop);
    }
    if (no_tm) {
        vec3 fg = clamp(max(data.rgb / data.a, vec3(0.0)) * u_sky_color.w, vec3(0.0), vec3(1.0));
        o_color = vec4(fast_iec_srgb(bg_lin * (1.0 - data.a) + fg * data.a), 1.0);
        return;
    }
    vec3 lin = max(data.rgb / data.a, vec3(0.0)) * u_sky_color.w;
    vec3 body = clamp((lin * (2.51 * lin + 0.03)) / (lin * (2.43 * lin + 0.59) + 0.14), vec3(0.0), vec3(1.0)) * data.a;
    vec3 rgb = bg_lin * (1.0 - data.a) + body;
    o_color = vec4(fast_iec_srgb(rgb), 1.0);
}
";

// Projected GPU skinning via RGBA32F texelFetch bone texture (4 cols x active_joints rows).
// Identity-UV variants skip MaterialBlock UBO loads and dot products completely.
#[cfg(feature = "extras")]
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

#[cfg(feature = "extras")]
const VS_PROJECTED_SKIN1: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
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

#[cfg(feature = "extras")]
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

#[cfg(feature = "extras")]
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

#[cfg(feature = "extras")]
const VS_PROJECTED_SKIN4: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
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

#[cfg(feature = "extras")]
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
#[cfg(feature = "extras")]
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
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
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

#[cfg(feature = "extras")]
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

#[cfg(feature = "extras")]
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
#[cfg(feature = "extras")]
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

#[cfg(feature = "extras")]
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

#[cfg(feature = "extras")]
const VS_OPAQUE_MVP: &str = r"#version 300 es
precision highp float;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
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

#[cfg(feature = "extras")]
const VS_SKIN_OPAQUE_MVP: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
};
layout(std140) uniform JointBlock {
    vec4 u_joints[768];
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
    int j0 = int(a_joints.x) * 3;
    vec4 r0 = u_joints[j0], r1 = u_joints[j0 + 1], r2 = u_joints[j0 + 2];
    if (a_weights.y > 0.0) {
        int j1 = int(a_joints.y) * 3;
        r0 = r0 * a_weights.x + u_joints[j1] * a_weights.y;
        r1 = r1 * a_weights.x + u_joints[j1 + 1] * a_weights.y;
        r2 = r2 * a_weights.x + u_joints[j1 + 2] * a_weights.y;
        if (a_weights.z > 0.0) {
            int j2 = int(a_joints.z) * 3;
            r0 += u_joints[j2] * a_weights.z;
            r1 += u_joints[j2 + 1] * a_weights.z;
            r2 += u_joints[j2 + 2] * a_weights.z;
            if (a_weights.w > 0.0) {
                int j3 = int(a_joints.w) * 3;
                r0 += u_joints[j3] * a_weights.w;
                r1 += u_joints[j3 + 1] * a_weights.w;
                r2 += u_joints[j3 + 2] * a_weights.w;
            }
        }
    }
    vec3 posed = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
    gl_Position = a_m0 * posed.x + a_m1 * posed.y + a_m2 * posed.z + a_m3;
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
}
";

#[cfg(feature = "extras")]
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
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
};
layout(std140) uniform JointBlock {
    vec4 u_joints[768];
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
invariant gl_Position;
void main() {
    int j0 = int(a_joints.x) * 3;
    vec4 r0 = u_joints[j0], r1 = u_joints[j0 + 1], r2 = u_joints[j0 + 2];
    if (a_weights.y > 0.0) {
        int j1 = int(a_joints.y) * 3;
        r0 = r0 * a_weights.x + u_joints[j1] * a_weights.y;
        r1 = r1 * a_weights.x + u_joints[j1 + 1] * a_weights.y;
        r2 = r2 * a_weights.x + u_joints[j1 + 2] * a_weights.y;
        if (a_weights.z > 0.0) {
            int j2 = int(a_joints.z) * 3;
            r0 += u_joints[j2] * a_weights.z;
            r1 += u_joints[j2 + 1] * a_weights.z;
            r2 += u_joints[j2 + 2] * a_weights.z;
            if (a_weights.w > 0.0) {
                int j3 = int(a_joints.w) * 3;
                r0 += u_joints[j3] * a_weights.w;
                r1 += u_joints[j3 + 1] * a_weights.w;
                r2 += u_joints[j3 + 2] * a_weights.w;
            }
        }
    }
    vec4 p4 = vec4(a_pos, 1.0);
    vec3 posed_p = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 p = model * vec4(posed_p, 1.0);
    gl_Position = u_vp * p;
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
}
";

// Ultra-lean linear-output unlit fragment shaders (hardware SRGB8_ALPHA8 decode).
#[cfg(feature = "extras")]
const FS_OPAQUE_RAW: &str = r"#version 300 es
precision highp float;
uniform sampler2D u_base_map;
in vec2 v_uv;
out vec4 o_color;
void main() {
    o_color = vec4(texture(u_base_map, v_uv).rgb, 1.0);
}
";

#[cfg(feature = "extras")]
const FS_OPAQUE: &str = r"#version 300 es
precision highp float;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
};
uniform sampler2D u_base_map;
in vec2 v_uv;
out vec4 o_color;
void main() {
    o_color = vec4(texture(u_base_map, v_uv).rgb * u_base.rgb, 1.0);
}
";

#[cfg(feature = "extras")]
const FS_OPAQUE_SOLID: &str = r"#version 300 es
precision highp float;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
};
out vec4 o_color;
void main() {
    o_color = vec4(u_base.rgb, 1.0);
}
";

#[cfg(feature = "extras")]
const FS_CUTOUT: &str = r"#version 300 es
precision highp float;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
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

// General unlit shaders (vertex colors, emissive, fog, or mirrored single-sided).
#[cfg(feature = "extras")]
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
out vec3 v_world;
out vec2 v_uv;
out vec4 v_color;
out float v_handed;
invariant gl_Position;
void main() {
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 p = model * vec4(a_pos, 1.0);
    gl_Position = u_vp * p;
    v_world = p.xyz;
    v_uv = a_uv;
    v_color = a_color;
    v_handed = sign(dot(cross(a_m0.xyz, a_m1.xyz), a_m2.xyz));
}
";

#[cfg(feature = "extras")]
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
    vec4 u_joints[768];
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
out vec3 v_world;
out vec2 v_uv;
out vec4 v_color;
out float v_handed;
invariant gl_Position;
void main() {
    int j0 = int(a_joints.x) * 3;
    vec4 r0 = u_joints[j0], r1 = u_joints[j0 + 1], r2 = u_joints[j0 + 2];
    if (a_weights.y > 0.0) {
        int j1 = int(a_joints.y) * 3;
        r0 = r0 * a_weights.x + u_joints[j1] * a_weights.y;
        r1 = r1 * a_weights.x + u_joints[j1 + 1] * a_weights.y;
        r2 = r2 * a_weights.x + u_joints[j1 + 2] * a_weights.y;
        if (a_weights.z > 0.0) {
            int j2 = int(a_joints.z) * 3;
            r0 += u_joints[j2] * a_weights.z;
            r1 += u_joints[j2 + 1] * a_weights.z;
            r2 += u_joints[j2 + 2] * a_weights.z;
            if (a_weights.w > 0.0) {
                int j3 = int(a_joints.w) * 3;
                r0 += u_joints[j3] * a_weights.w;
                r1 += u_joints[j3 + 1] * a_weights.w;
                r2 += u_joints[j3 + 2] * a_weights.w;
            }
        }
    }
    vec4 p4 = vec4(a_pos, 1.0);
    vec3 posed_p = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 p = model * vec4(posed_p, 1.0);
    gl_Position = u_vp * p;
    v_world = p.xyz;
    v_uv = a_uv;
    v_color = a_color;
    v_handed = sign(dot(cross(a_m0.xyz, a_m1.xyz), a_m2.xyz));
}
";

#[cfg(feature = "extras")]
const GLSL_FS_UBOS: &str = r"layout(std140) uniform FrameBlock {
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
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
};
layout(std140) uniform LightsBlock {
    vec4 u_light_meta;
    vec4 u_ambient_sky;
    vec4 u_ambient_gnd;
    vec4 u_fog_color;
    vec4 u_fog_params;
    vec4 u_sky_color;
    vec4 u_sun_dir;
    vec4 u_post_params;
    vec4 u_post_extra;
    vec4 u_ssao_dof;
    vec4 u_grade_dof;
    vec4 u_hdr_env_params;
    vec4 u_clip_planes[4];
    vec4 u_clip_shadow;
    vec4 u_point_shadow_pos;
    vec4 u_point_shadow_cfg;
    vec4 u_csm_splits;
    mat4 u_csm_vp[3];
    vec4 u_sh9[9];
};";

#[cfg(feature = "extras")]
const GLSL_DISPLAY_OUT: &str = r"vec2 uv_xform(vec2 p, int i) {
    vec3 q = vec3(p, 1.0);
    return vec2(dot(u_uv_rows[i].xyz, q), dot(u_uv_rows[i + 1].xyz, q));
}
vec3 apply_fog(vec3 col, vec3 world_pos) {
    float mode = u_ambient_gnd.w;
    if (mode < 0.5) { return col; }
    float dist = length(world_pos - u_eye.xyz);
    float factor = 0.0;
    if (mode < 1.5) {
        factor = clamp((dist - u_fog_params.x) / max(u_fog_params.y - u_fog_params.x, 1e-4), 0.0, 1.0);
    } else {
        float d = dist * u_fog_color.w;
        factor = 1.0 - exp(-d * d);
    }
    if (u_fog_params.z > 0.0) {
        factor *= exp(-max(world_pos.y, 0.0) * u_fog_params.z);
    }
    return mix(col, u_fog_color.rgb, clamp(factor, 0.0, 1.0));
}
vec3 komyo_display_out(vec3 lin) {
    vec3 c = max(lin, vec3(0.0)) * u_sky_color.w;
    int tm = int(u_sun_dir.w + 0.5);
    vec3 m;
    if (tm == 4) {
        m = clamp(c, vec3(0.0), vec3(1.0));
    } else if (tm == 3) {
        m = c / (vec3(1.0) + c);
    } else if (tm == 2) {
        float x = min(c.r, min(c.g, c.b));
        float off = x < 0.08 ? x - 6.25 * x * x : 0.04;
        c -= off;
        float pk = max(c.r, max(c.g, c.b));
        if (pk < 0.8) { m = c; }
        else {
            float np = 1.0 - 0.04 / (pk - 0.6);
            c *= np / pk;
            m = mix(c, vec3(np), 1.0 - 1.0 / (0.15 * (pk - np) + 1.0));
        }
    } else {
        const mat3 ai = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
        const mat3 ao = mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
        vec3 v = ai * (c / 0.6);
        m = clamp(ao * ((v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081)), vec3(0.0), vec3(1.0));
    }
    m = clamp(m, vec3(0.0), vec3(1.0));
    return mix(pow(m, vec3(1.0 / 2.4)) * 1.055 - 0.055, m * 12.92, lessThanEqual(m, vec3(0.0031308)));
}";

#[cfg(feature = "extras")]
const FS_COLOR: &str = r"#version 300 es
precision highp float;
#pragma komyo_fs_ubos
uniform sampler2D u_base_map;
uniform sampler2D u_emissive_map;
in vec3 v_world;
in vec2 v_uv;
in vec4 v_color;
in float v_handed;
#ifdef KOMYO_WBOIT
layout(location = 0) out vec4 o_accum;
layout(location = 1) out vec4 o_reveal;
#else
out vec4 o_color;
#endif
#pragma komyo_display_out
void main() {
    if (u_clip_shadow.x > 0.5) {
        for (int i = 0; i < 4; i++) {
            if (float(i) < u_clip_shadow.x && dot(v_world, u_clip_planes[i].xyz) + u_clip_planes[i].w < 0.0) {
                discard;
            }
        }
    }
    vec4 albedo = texture(u_base_map, uv_xform(v_uv, 0));
    float alpha = u_base.a * v_color.a * albedo.a;
    bool facing = gl_FrontFacing == (v_handed > 0.0);
    if (alpha < u_options_m.z || (u_flags.z < 0.5 && !facing) || (u_flags.z > 1.5 && facing)) { discard; }
    vec3 glow = vec3(0.0);
    if (dot(u_emission.xyz, u_emission.xyz) > 0.0) {
        glow = u_emission.xyz * texture(u_emissive_map, uv_xform(v_uv, 6)).rgb;
    }
    vec3 out_rgb = albedo.rgb * u_base.rgb * v_color.rgb + glow;
    if (u_ambient_gnd.w > 0.5) {
        out_rgb = apply_fog(out_rgb, v_world);
    }
#ifdef KOMYO_WBOIT
    float a = clamp(alpha, 0.0, 0.999);
    if (a < 0.002) { discard; }
    float dist = length(v_world - u_eye.xyz);
    float w = clamp(a * (10.0 / (1e-5 + pow(dist / 5.0, 2.0) + pow(dist / 200.0, 6.0))), 1e-2, 3e3);
    o_accum = vec4(out_rgb * a, a) * w;
    o_reveal = vec4(-log(max(1.0 - a, 1e-4)), 0.0, 0.0, 0.0);
#else
    vec3 out_c = u_options.z > 0.5 ? komyo_display_out(out_rgb) : out_rgb;
    o_color = vec4(out_c, u_flags.y > 0.5 ? alpha : 1.0);
#endif
}
";

// Full PBR + studio IBL + shadows + Ink shaders (linear output).
#[cfg(feature = "extras")]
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
invariant gl_Position;
#ifdef KOMYO_MTOON_OUTLINE
layout(std140) uniform MaterialBlock {
    vec4 u_base; vec4 u_emission; vec4 u_options_m; vec4 u_flags; vec4 u_uv_rows[8];
    vec4 u_phys0; vec4 u_phys1; vec4 u_phys2; vec4 u_occ_uv[2]; vec4 u_phys3; vec4 u_phys4;
    vec4 u_phys5; vec4 u_stylized; vec4 u_custom_p0; vec4 u_custom_p1;
};
#endif
void main() {
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 p = model * vec4(a_pos, 1.0);
    vec3 wn = mat3(a_nx.xyz, a_ny.xyz, a_nz.xyz) * a_normal;
#ifdef KOMYO_MTOON_OUTLINE
    float wn_len = length(wn);
    if (wn_len > 1e-6) { p.xyz += (wn / wn_len) * u_phys4.w; }
#endif
    gl_Position = u_vp * p;
    v_world = p.xyz;
    v_normal = wn;
    v_uv = a_uv;
    v_color = a_color;
    v_handed = sign(dot(cross(a_m0.xyz, a_m1.xyz), a_m2.xyz));
}
";

#[cfg(feature = "extras")]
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
    vec4 u_joints[768];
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
invariant gl_Position;
#ifdef KOMYO_MTOON_OUTLINE
layout(std140) uniform MaterialBlock {
    vec4 u_base; vec4 u_emission; vec4 u_options_m; vec4 u_flags; vec4 u_uv_rows[8];
    vec4 u_phys0; vec4 u_phys1; vec4 u_phys2; vec4 u_occ_uv[2]; vec4 u_phys3; vec4 u_phys4;
    vec4 u_phys5; vec4 u_stylized; vec4 u_custom_p0; vec4 u_custom_p1;
};
#endif
vec3 safe_unit(vec3 v) { return v * inversesqrt(max(1e-22, dot(v, v))); }
void main() {
    int j0 = int(a_joints.x) * 3;
    vec4 r0 = u_joints[j0], r1 = u_joints[j0 + 1], r2 = u_joints[j0 + 2];
    if (a_weights.y > 0.0) {
        int j1 = int(a_joints.y) * 3;
        r0 = r0 * a_weights.x + u_joints[j1] * a_weights.y;
        r1 = r1 * a_weights.x + u_joints[j1 + 1] * a_weights.y;
        r2 = r2 * a_weights.x + u_joints[j1 + 2] * a_weights.y;
        if (a_weights.z > 0.0) {
            int j2 = int(a_joints.z) * 3;
            r0 += u_joints[j2] * a_weights.z;
            r1 += u_joints[j2 + 1] * a_weights.z;
            r2 += u_joints[j2 + 2] * a_weights.z;
            if (a_weights.w > 0.0) {
                int j3 = int(a_joints.w) * 3;
                r0 += u_joints[j3] * a_weights.w;
                r1 += u_joints[j3 + 1] * a_weights.w;
                r2 += u_joints[j3 + 2] * a_weights.w;
            }
        }
    }
    vec4 p4 = vec4(a_pos, 1.0);
    vec3 posed_p = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
#ifdef KOMYO_SKIN_COFACTOR
    vec3 a = vec3(r0.x, r1.x, r2.x);
    vec3 b = vec3(r0.y, r1.y, r2.y);
    vec3 c = vec3(r0.z, r1.z, r2.z);
    vec3 sizes = max(max(abs(a), abs(b)), abs(c));
    float scale = max(max(sizes.x, sizes.y), sizes.z);
    float divisor = scale > 0.0 ? scale : 1.0;
    a /= divisor; b /= divisor; c /= divisor;
    mat3 cof = mat3(cross(b, c), cross(c, a), cross(a, b));
    float det = dot(a, cof[0]);
    vec3 n = det != 0.0 ? (cof * a_normal) * sign(det) : mat3(a, b, c) * a_normal;
    float mag = max(max(abs(n.x), abs(n.y)), abs(n.z));
    vec3 posed_n = mag > 0.0 ? safe_unit(n / mag) : a_normal;
#else
    vec3 nn = vec3(dot(r0.xyz, a_normal), dot(r1.xyz, a_normal), dot(r2.xyz, a_normal));
    vec3 posed_n = dot(nn, nn) > 1e-18 ? safe_unit(nn) : a_normal;
#endif

    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 p = model * vec4(posed_p, 1.0);
    vec3 wn = mat3(a_nx.xyz, a_ny.xyz, a_nz.xyz) * posed_n;
#ifdef KOMYO_MTOON_OUTLINE
    float wn_len = length(wn);
    if (wn_len > 1e-6) { p.xyz += (wn / wn_len) * u_phys4.w; }
#endif
    gl_Position = u_vp * p;
    v_world = p.xyz;
    v_normal = wn;
    v_uv = a_uv;
    v_color = a_color;
    v_handed = sign(dot(cross(a_m0.xyz, a_m1.xyz), a_m2.xyz));
}
";

#[cfg(feature = "extras")]
const FS_MAIN: &str = r"#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
precision highp sampler2DShadow;
#pragma komyo_fs_ubos
uniform sampler2D u_base_map;
uniform sampler2D u_normal_map;
uniform sampler2D u_mr_map;
uniform sampler2D u_emissive_map;
uniform sampler2D u_occlusion_map;
uniform sampler2DShadow u_shadow_map;
#ifdef KOMYO_FS_POINT_SHADOW
uniform sampler2DShadow u_point_shadow_map;
#endif
uniform sampler2D u_env_map;
uniform sampler2D u_refraction_map;
uniform highp sampler2D u_light_tex;
uniform highp usampler2D u_tile_grid;
#ifdef KOMYO_KSL
uniform float u_time;
in vec3 v_local_pos;
#endif
in vec3 v_world;
in vec3 v_normal;
in vec2 v_uv;
in vec4 v_color;
in float v_handed;
#ifdef KOMYO_WBOIT
layout(location = 0) out vec4 o_accum;
layout(location = 1) out vec4 o_reveal;
#else
out vec4 o_color;
#endif

#pragma komyo_display_out

void emit_fragment(vec3 rgb, float alpha, vec3 world_pos) {
#ifdef KOMYO_WBOIT
    float a = clamp(alpha, 0.0, 0.999);
    if (a < 0.002) { discard; }
    float dist = length(world_pos - u_eye.xyz);
    float w = clamp(a * (10.0 / (1e-5 + pow(dist / 5.0, 2.0) + pow(dist / 200.0, 6.0))), 1e-2, 3e3);
    o_accum = vec4(rgb * a, a) * w;
    o_reveal = vec4(-log(max(1.0 - a, 1e-4)), 0.0, 0.0, 0.0);
#else
    vec3 out_c = u_options.z > 0.5 ? komyo_display_out(rgb) : rgb;
    o_color = vec4(out_c, u_flags.y > 0.5 ? alpha : 1.0);
#endif
}

vec3 safe_unit(vec3 v) { return v * inversesqrt(max(1e-22, dot(v, v))); }

float sample_shadow_region(vec3 q, vec2 quad_off, vec2 quad_scale, float bias_scale, float ndl) {
    float inv_sz = u_clip_shadow.y > 0.0 ? u_clip_shadow.y : (1.0 / 1024.0);
    vec2 local_uv = q.xy * 0.5 + 0.5;
    vec2 margin = vec2(inv_sz * 1.5);
    vec2 uv_min = quad_off + margin;
    vec2 uv_max = quad_off + quad_scale - margin;
    vec2 coord = clamp(quad_off + local_uv * quad_scale, uv_min, uv_max);
    float slope = clamp(1.0 - ndl, 0.0, 1.0);
    float base_bias = (0.00075 + 0.0024 * slope) * bias_scale;
    float softness = u_post_extra.z;
    if (softness <= 0.001) {
        float ref_z = q.z - base_bias;
        float s = 0.0;
        s += texture(u_shadow_map, vec3(clamp(coord + vec2(-0.5, -0.5) * inv_sz, uv_min, uv_max), ref_z));
        s += texture(u_shadow_map, vec3(clamp(coord + vec2( 0.5, -0.5) * inv_sz, uv_min, uv_max), ref_z));
        s += texture(u_shadow_map, vec3(clamp(coord + vec2(-0.5,  0.5) * inv_sz, uv_min, uv_max), ref_z));
        s += texture(u_shadow_map, vec3(clamp(coord + vec2( 0.5,  0.5) * inv_sz, uv_min, uv_max), ref_z));
        return s * 0.25;
    }
    float ref_z = q.z - (base_bias + 0.00025 * softness * bias_scale);
    float phi = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float spread = (softness * 2.0) * inv_sz;
    float s = 0.0;
    for (int i = 0; i < 12; i++) {
        float r = sqrt((float(i) + 0.5) / 12.0) * spread;
        float theta = float(i) * 2.39996323 + phi;
        vec2 tap = clamp(coord + vec2(cos(theta), sin(theta)) * r, uv_min, uv_max);
        s += texture(u_shadow_map, vec3(tap, ref_z));
    }
    return s * (1.0 / 12.0);
}

float visibility(vec3 p, vec3 n_geo, vec3 l_dir) {
    float ndl = clamp(dot(n_geo, l_dir), 0.0, 1.0);
    vec3 pb = p + n_geo * (0.014 * (1.0 - ndl) + 0.003);
    vec4 lp = u_light_vp * vec4(pb, 1.0);
    if (lp.w <= 1e-5) {
        return 1.0;
    }
    vec3 q = lp.xyz / lp.w;
    if (abs(q.x) >= 0.998 || abs(q.y) >= 0.998 || q.z <= 0.0 || q.z >= 1.0) {
        return 1.0;
    }
    return sample_shadow_region(q, vec2(0.0), vec2(1.0), 1.0, ndl);
}

float visibility_spot(vec3 p, vec3 n_geo, vec3 l_dir) {
    float ndl = clamp(dot(n_geo, l_dir), 0.0, 1.0);
    vec3 pb = p + n_geo * (0.014 * (1.0 - ndl) + 0.003);
    vec4 lp = u_light_vp * vec4(pb, 1.0);
    if (lp.w <= 1e-5) {
        return 1.0;
    }
    vec3 q = lp.xyz / lp.w;
    if (abs(q.x) >= 0.998 || abs(q.y) >= 0.998 || q.z <= 0.0 || q.z >= 1.0) {
        return 1.0;
    }
    if (u_clip_shadow.w > 1.5) {
        return sample_shadow_region(q, vec2(0.5, 0.5), vec2(0.5), 1.2, ndl);
    }
    return sample_shadow_region(q, vec2(0.0), vec2(1.0), 1.0, ndl);
}

float visibility_csm(vec3 p, vec3 n_geo, vec3 l_dir) {
    if (u_clip_shadow.w < 1.5) {
        return visibility(p, n_geo, l_dir);
    }
    float ndl = clamp(dot(n_geo, l_dir), 0.0, 1.0);
    vec3 pb = p + n_geo * (0.014 * (1.0 - ndl) + 0.003);
    vec4 lp0 = u_csm_vp[0] * vec4(pb, 1.0);
    vec3 q0 = lp0.xyz / max(lp0.w, 1e-5);
    float e0 = max(abs(q0.x), abs(q0.y));
    if (e0 < 0.98 && q0.z > 0.0 && q0.z < 1.0) {
        float s0 = sample_shadow_region(q0, vec2(0.0, 0.0), vec2(0.5), 1.0, ndl);
        if (e0 > 0.84) {
            vec4 lp1 = u_csm_vp[1] * vec4(pb, 1.0);
            vec3 q1 = lp1.xyz / max(lp1.w, 1e-5);
            if (max(abs(q1.x), abs(q1.y)) < 0.98 && q1.z > 0.0 && q1.z < 1.0) {
                float s1 = sample_shadow_region(q1, vec2(0.5, 0.0), vec2(0.5), 1.35, ndl);
                return mix(s0, s1, smoothstep(0.84, 0.98, e0));
            }
        }
        return s0;
    }
    vec4 lp1 = u_csm_vp[1] * vec4(pb, 1.0);
    vec3 q1 = lp1.xyz / max(lp1.w, 1e-5);
    float e1 = max(abs(q1.x), abs(q1.y));
    if (e1 < 0.98 && q1.z > 0.0 && q1.z < 1.0) {
        float s1 = sample_shadow_region(q1, vec2(0.5, 0.0), vec2(0.5), 1.35, ndl);
        if (u_clip_shadow.w > 2.5 && e1 > 0.84) {
            vec4 lp2 = u_csm_vp[2] * vec4(pb, 1.0);
            vec3 q2 = lp2.xyz / max(lp2.w, 1e-5);
            if (max(abs(q2.x), abs(q2.y)) < 0.98 && q2.z > 0.0 && q2.z < 1.0) {
                float s2 = sample_shadow_region(q2, vec2(0.0, 0.5), vec2(0.5), 1.8, ndl);
                return mix(s1, s2, smoothstep(0.84, 0.98, e1));
            }
        }
        return s1;
    }
    if (u_clip_shadow.w > 2.5) {
        vec4 lp2 = u_csm_vp[2] * vec4(pb, 1.0);
        vec3 q2 = lp2.xyz / max(lp2.w, 1e-5);
        if (max(abs(q2.x), abs(q2.y)) < 0.99 && q2.z > 0.0 && q2.z < 1.0) {
            return sample_shadow_region(q2, vec2(0.0, 0.5), vec2(0.5), 1.8, ndl);
        }
    }
    return 1.0;
}

#ifdef KOMYO_FS_POINT_SHADOW
float point_visibility(vec3 world_pos, vec3 n, vec3 l_dir) {
    vec3 rel = world_pos - u_point_shadow_pos.xyz;
    float range = max(u_point_shadow_cfg.x, 0.5);
    float len = length(rel);
    if (len >= range || len < 1e-4) {
        return 1.0;
    }
    bool front_hemi = rel.z >= 0.0;
    vec3 p = vec3(rel.x, rel.y, front_hemi ? rel.z : -rel.z);
    vec3 dir = p / len;
    vec2 para = (dir.xy / (dir.z + 1.0)) * 0.98;
    float inv_h = u_point_shadow_cfg.w > 0.0 ? u_point_shadow_cfg.w : (1.0 / 512.0);
    vec2 hemi_uv = clamp(para * 0.5 + 0.5, vec2(inv_h * 1.5), vec2(1.0 - inv_h * 1.5));
    vec2 atlas_uv = vec2(hemi_uv.x * 0.5 + (front_hemi ? 0.0 : 0.5), hemi_uv.y);
    float bias = 0.0025 + 0.0045 * (1.0 - clamp(dot(n, l_dir), 0.0, 1.0));
    float ref_z = (len / range) - bias;
    vec2 texel = vec2(inv_h * 0.5, inv_h);
    vec2 uv_min = vec2(front_hemi ? inv_h * 0.75 : 0.5 + inv_h * 0.75, inv_h * 1.5);
    vec2 uv_max = vec2(front_hemi ? 0.5 - inv_h * 0.75 : 1.0 - inv_h * 0.75, 1.0 - inv_h * 1.5);
    float s = 0.0;
    s += texture(u_point_shadow_map, vec3(clamp(atlas_uv + vec2(-0.5, -0.5) * texel, uv_min, uv_max), ref_z));
    s += texture(u_point_shadow_map, vec3(clamp(atlas_uv + vec2( 0.5, -0.5) * texel, uv_min, uv_max), ref_z));
    s += texture(u_point_shadow_map, vec3(clamp(atlas_uv + vec2(-0.5,  0.5) * texel, uv_min, uv_max), ref_z));
    s += texture(u_point_shadow_map, vec3(clamp(atlas_uv + vec2( 0.5,  0.5) * texel, uv_min, uv_max), ref_z));
    return s * 0.25;
}
#endif

vec3 decode_env_texel(vec4 s) {
    vec3 rgb = u_hdr_env_params.x > 1.5 ? (s.rgb * (s.a * 16.0)) : s.rgb;
    return rgb * u_hdr_env_params.y;
}
vec2 equirect_uv(vec3 d) {
    float u = atan(d.z, d.x) / 6.28318530718 + 0.5 + u_hdr_env_params.z / 6.28318530718;
    float v = acos(clamp(d.y, -1.0, 1.0)) / 3.14159265359;
    return vec2(u, v);
}
vec3 rotate_env_dir(vec3 d) {
    float rot = u_hdr_env_params.z;
    if (abs(rot) < 1e-5) { return d; }
    float c = cos(rot);
    float s = sin(rot);
    return vec3(d.x * c - d.z * s, d.y, d.x * s + d.z * c);
}
vec3 eval_sh9(vec3 n) {
    vec3 d = safe_unit(rotate_env_dir(n));
    vec3 c = u_sh9[0].xyz * 0.2820948
           + u_sh9[1].xyz * (0.48860252 * d.y)
           + u_sh9[2].xyz * (0.48860252 * d.z)
           + u_sh9[3].xyz * (0.48860252 * d.x)
           + u_sh9[4].xyz * (1.0925485 * d.x * d.y)
           + u_sh9[5].xyz * (1.0925485 * d.y * d.z)
           + u_sh9[6].xyz * (0.31539157 * (3.0 * d.z * d.z - 1.0))
           + u_sh9[7].xyz * (1.0925485 * d.x * d.z)
           + u_sh9[8].xyz * (0.54627424 * (d.x * d.x - d.y * d.y));
    return max(c, vec3(0.0)) * u_hdr_env_params.y;
}
vec3 sample_pmrem_band(vec2 uv, int band, float mips, float half_v) {
    float v_clamped = clamp(uv.y, half_v, 1.0 - half_v);
    float atlas_v = (float(band) + v_clamped) / mips;
    vec4 s = textureLod(u_env_map, vec2(uv.x, atlas_v), 0.0);
    return (s.rgb * (s.a * 16.0)) * u_hdr_env_params.y;
}
vec3 sample_pmrem(vec3 r, float rough) {
    float mips = max(u_hdr_env_params.w, 1.0);
    vec2 uv = equirect_uv(safe_unit(r));
    int tex_h = textureSize(u_env_map, 0).y;
    float band_h = max(float(tex_h) / mips, 1.0);
    float half_v = 0.5 / band_h;
    float mip_f = sqrt(clamp(rough, 0.0, 1.0)) * max(mips - 1.0, 0.0);
    int m0 = int(floor(mip_f));
    int m1 = min(m0 + 1, int(mips + 0.5) - 1);
    vec3 c0 = sample_pmrem_band(uv, m0, mips, half_v);
    if (m0 == m1) { return c0; }
    vec3 c1 = sample_pmrem_band(uv, m1, mips, half_v);
    return mix(c0, c1, fract(mip_f));
}
vec3 sample_hdr_env(vec3 d) {
    return decode_env_texel(textureLod(u_env_map, equirect_uv(safe_unit(d)), 0.0));
}
vec3 sample_hdr_env_blur(vec3 r, float blur) {
    if (u_hdr_env_params.x > 2.5) {
        return sample_pmrem(r, clamp(sqrt(max(blur / 0.45, 0.0)), 0.0, 1.0));
    }
    vec3 d = safe_unit(r);
    vec3 c = sample_hdr_env(d);
    if (blur <= 0.02) {
        return c;
    }
    vec3 up = abs(d.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 t = safe_unit(cross(up, d));
    vec3 b = cross(d, t);
    float spread = clamp(blur * 1.15, 0.02, 0.75);
    vec3 sum = c * 2.0;
    sum += sample_hdr_env(d + t * spread);
    sum += sample_hdr_env(d - t * spread);
    sum += sample_hdr_env(d + b * spread);
    sum += sample_hdr_env(d - b * spread);
    return sum * (1.0 / 6.0);
}
vec3 eval_hdr_irradiance(vec3 n) {
    if (u_sh9[0].w > 0.5) {
        return eval_sh9(n);
    }
    vec3 d = safe_unit(n);
    vec3 up = abs(d.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 t = safe_unit(cross(up, d));
    vec3 b = cross(d, t);
    vec3 c0 = sample_hdr_env(d);
    vec3 c1 = sample_hdr_env(d * 0.7 + t * 0.714);
    vec3 c2 = sample_hdr_env(d * 0.7 - t * 0.357 + b * 0.618);
    vec3 c3 = sample_hdr_env(d * 0.7 - t * 0.357 - b * 0.618);
    return c0 * 0.4 + (c1 + c2 + c3) * 0.2;
}
#ifdef KOMYO_FS_STYLIZED
float hash31_s(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}
float noise3d(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hash31_s(i + vec3(0.0, 0.0, 0.0));
    float n100 = hash31_s(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash31_s(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash31_s(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash31_s(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash31_s(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash31_s(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash31_s(i + vec3(1.0, 1.0, 1.0));
    float nx00 = mix(n000, n100, f.x);
    float nx10 = mix(n010, n110, f.x);
    float nx01 = mix(n001, n101, f.x);
    float nx11 = mix(n011, n111, f.x);
    return mix(mix(nx00, nx10, f.y), mix(nx01, nx11, f.y), f.z);
}
float fbm3d(vec3 p) {
    return noise3d(p) * 0.625
        + noise3d(p * 2.03 + vec3(7.1, 3.7, 5.3)) * 0.25
        + noise3d(p * 4.07 + vec3(19.3, 11.7, 13.1)) * 0.125;
}
#endif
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
vec3 eval_ibl_env(vec3 r, float blur, int preset) {
    if (u_hdr_env_params.x > 0.5) {
        return sample_hdr_env_blur(r, blur);
    }
    if (preset == 0) {
        return studio(r, blur);
    }
    vec3 sun = safe_unit(u_sun_dir.xyz);
    float mu = max(dot(r, sun), 0.0);
    float lobe_exp = mix(48.0, 4.0, clamp(blur * 2.2, 0.0, 1.0));
    float sun_lobe = pow(max(mu, 1e-4), lobe_exp) * mix(2.8, 0.35, clamp(blur * 2.2, 0.0, 1.0));
    float y = clamp(r.y, 0.0, 1.0);
    if (preset == 1) {
        vec3 zenith = vec3(0.14, 0.36, 0.84);
        vec3 hor = vec3(0.70, 0.82, 0.98);
        vec3 gnd = vec3(0.18, 0.16, 0.13);
        vec3 up_col = mix(hor, zenith, smoothstep(0.0, 0.75, y));
        vec3 base_env = mix(gnd, up_col, smoothstep(-0.15 - blur, 0.12 + blur, r.y));
        return base_env + vec3(2.4, 2.1, 1.65) * sun_lobe;
    }
    if (preset == 2) {
        vec3 sun_low = safe_unit(vec3(sun.x, clamp(sun.y, 0.06, 0.28), sun.z));
        float mu_low = max(dot(r, sun_low), 0.0);
        float glow = pow(max(mu_low, 1e-4), mix(36.0, 3.5, clamp(blur * 2.2, 0.0, 1.0))) * mix(3.2, 0.55, clamp(blur * 2.2, 0.0, 1.0));
        vec3 zenith = vec3(0.10, 0.12, 0.34);
        vec3 hor = vec3(1.45, 0.48, 0.18);
        vec3 gnd = vec3(0.09, 0.05, 0.04);
        vec3 up_col = mix(hor, zenith, smoothstep(0.0, 0.65, y));
        vec3 base_env = mix(gnd, up_col, smoothstep(-0.15 - blur, 0.12 + blur, r.y));
        return base_env + vec3(2.2, 0.95, 0.35) * glow;
    }
    vec3 zenith = vec3(0.016, 0.028, 0.072);
    vec3 hor = vec3(0.055, 0.082, 0.165);
    vec3 gnd = vec3(0.012, 0.015, 0.026);
    vec3 up_col = mix(hor, zenith, smoothstep(0.0, 0.7, y));
    vec3 base_env = mix(gnd, up_col, smoothstep(-0.15 - blur, 0.15 + blur, r.y));
    return base_env + vec3(0.55, 0.72, 1.15) * sun_lobe;
}
vec3 eval_ibl_irradiance(vec3 n, int preset) {
    if (u_hdr_env_params.x > 0.5) {
        return eval_hdr_irradiance(n);
    }
    float t = n.y * 0.5 + 0.5;
    if (preset == 0) {
        return mix(vec3(0.17, 0.113, 0.105), vec3(0.54, 0.62, 0.79), t);
    }
    if (preset == 1) {
        vec3 sun = safe_unit(u_sun_dir.xyz);
        float sun_h = max(dot(n, sun), 0.0) * 0.22;
        return mix(vec3(0.16, 0.15, 0.13), vec3(0.42, 0.62, 0.94), t) + vec3(0.28, 0.25, 0.20) * sun_h;
    }
    if (preset == 2) {
        vec3 sun = safe_unit(vec3(u_sun_dir.x, 0.2, u_sun_dir.z));
        float sun_h = max(dot(n, sun), 0.0) * 0.42;
        return mix(vec3(0.10, 0.06, 0.06), vec3(0.32, 0.24, 0.44), t) + vec3(0.75, 0.32, 0.12) * sun_h;
    }
    return mix(vec3(0.016, 0.020, 0.036), vec3(0.065, 0.095, 0.185), t);
}
vec2 env_brdf(float rough, float nv) {
    vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    vec4 r = rough * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    return vec2(-1.04, 1.04) * a004 + r.zw;
}
#ifdef KOMYO_FS_PHYS_EXT
float charlie_d(float rough, float nh) {
    float inv_r = 1.0 / max(rough * rough, 0.01);
    float sin2h = max(1.0 - nh * nh, 0.0078125);
    return (2.0 + inv_r) * pow(sin2h, inv_r * 0.5) / 6.2831853;
}
#endif
#ifndef KOMYO_FS_MTOON_ONLY
vec3 eval_direct_pbr(
    vec3 n,
    vec3 n_geo,
    vec3 view,
    vec3 l,
    float nv,
    float cc_nv,
    vec3 diffuse,
    vec3 f0,
    float rough,
    float a,
    float aniso,
    vec3 t_aniso,
    vec3 b_aniso,
    float at,
    float ab,
    float cc,
    float cc_rough,
    float cc_a,
    vec3 sheen_col,
    float has_sheen,
    float sheen_rough,
    vec3 radiance
) {
    float nl = clamp(dot(n, l), 0.0, 1.0);
#ifdef KOMYO_FS_PHYS_EXT
    float cc_nl = clamp(dot(n_geo, l), 0.0, 1.0);
    if (nl <= 0.0 && (cc <= 0.0 || cc_nl <= 0.0)) {
        return vec3(0.0);
    }
#else
    if (nl <= 0.0) {
        return vec3(0.0);
    }
#endif
    vec3 h = safe_unit(view + l);
    float nh = clamp(dot(n, h), 0.0, 1.0);
    float vh = clamp(dot(view, h), 0.0, 1.0);
    float distribution;
    float vis;
#ifdef KOMYO_FS_PHYS_EXT
    if (aniso > 0.01) {
        float th = dot(t_aniso, h);
        float bh = dot(b_aniso, h);
        float a2_aniso = at * ab;
        vec3 va = vec3(ab * th, at * bh, a2_aniso * nh);
        float w2 = a2_aniso / max(dot(va, va), 1e-6);
        distribution = a2_aniso * w2 * w2 / 3.141593;
        float tv = dot(t_aniso, view);
        float bv = dot(b_aniso, view);
        float tl = dot(t_aniso, l);
        float bl = dot(b_aniso, l);
        float lv = nl * length(vec3(at * tv, ab * bv, nv));
        float ll = nv * length(vec3(at * tl, ab * bl, nl));
        vis = 0.5 / max(lv + ll, 1e-5);
    } else {
        float a2 = a * a;
        float den = nh * nh * (a2 - 1.0) + 1.0;
        distribution = a2 / (3.141593 * den * den + 0.000001);
        float k = (rough + 1.0) * (rough + 1.0) * 0.125;
        vis = 0.25 / (mix(nl, 1.0, k) * mix(nv, 1.0, k));
    }
#else
    {
        float a2 = a * a;
        float den = nh * nh * (a2 - 1.0) + 1.0;
        distribution = a2 / (3.141593 * den * den + 0.000001);
        float k = (rough + 1.0) * (rough + 1.0) * 0.125;
        vis = 0.25 / (mix(nl, 1.0, k) * mix(nv, 1.0, k));
    }
#endif
    float ovh = 1.0 - vh;
    float ovh2 = ovh * ovh;
    vec3 fresnel = f0 + (1.0 - f0) * (ovh2 * ovh2 * ovh);
    vec3 spec = distribution * vis * fresnel;
    vec3 out_lobe = (diffuse * (1.0 - fresnel) / 3.141593 + spec) * nl;
#ifdef KOMYO_FS_PHYS_EXT
    if (has_sheen > 0.5) {
        float sh_d = charlie_d(sheen_rough, nh);
        float sh_v = 1.0 / (4.0 * (nl + nv - nl * nv) + 0.001);
        float sh_max = max(sheen_col.r, max(sheen_col.g, sheen_col.b));
        out_lobe = out_lobe * (1.0 - clamp(sh_max * 0.15, 0.0, 0.5))
            + sheen_col * (sh_d * sh_v * nl);
    }
    if (cc > 0.0) {
        float cc_nh = clamp(dot(n_geo, h), 0.0, 1.0);
        float cc_a2 = cc_a * cc_a;
        float cc_den = cc_nh * cc_nh * (cc_a2 - 1.0) + 1.0;
        float cc_dist = cc_a2 / (3.141593 * cc_den * cc_den + 0.000001);
        float cc_k = (cc_rough + 1.0) * (cc_rough + 1.0) * 0.125;
        float cc_vis = 0.25 / (mix(cc_nl, 1.0, cc_k) * mix(cc_nv, 1.0, cc_k));
        float f_cc = 0.04 + 0.96 * (ovh2 * ovh2 * ovh);
        float cc_spec = cc_dist * cc_vis * f_cc * cc * cc_nl;
        out_lobe = out_lobe * (1.0 - cc * f_cc) + vec3(cc_spec);
    }
#endif
    return out_lobe * radiance;
}
#endif
#if defined(KOMYO_FS_AREA_LIGHTS) && !defined(KOMYO_FS_MTOON_ONLY)
// Heitz 2016 LTC analytic clipped-quad irradiance + GGX specular for RectAreaLight.
vec3 integrate_edge_vec(vec3 v1, vec3 v2) {
    float x = dot(v1, v2);
    float y = abs(x);
    float a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
    float b = 3.4175940 + (4.1616724 + y) * y;
    float v = a / b;
    float theta_sintheta = (x > 0.0) ? v : 0.5 * inversesqrt(max(1.0 - x * x, 1e-7)) - v;
    return cross(v1, v2) * theta_sintheta;
}

int clip_quad_to_horizon(inout vec3 L[5]) {
    int config = 0;
    if (L[0].z > 0.0) config += 1;
    if (L[1].z > 0.0) config += 2;
    if (L[2].z > 0.0) config += 4;
    if (L[3].z > 0.0) config += 8;
    int n = 0;
    if (config == 0) {
        return 0;
    } else if (config == 1) {
        n = 3;
        L[1] = -L[1].z * L[0] + L[0].z * L[1];
        L[2] = -L[3].z * L[0] + L[0].z * L[3];
    } else if (config == 2) {
        n = 3;
        L[0] = -L[0].z * L[1] + L[1].z * L[0];
        L[2] = -L[2].z * L[1] + L[1].z * L[2];
    } else if (config == 3) {
        n = 4;
        L[2] = -L[2].z * L[1] + L[1].z * L[2];
        L[3] = -L[3].z * L[0] + L[0].z * L[3];
    } else if (config == 4) {
        n = 3;
        vec3 c12 = -L[1].z * L[2] + L[2].z * L[1];
        vec3 c23 = -L[3].z * L[2] + L[2].z * L[3];
        L[0] = c12;
        L[1] = L[2];
        L[2] = c23;
    } else if (config == 5) {
        n = 0;
    } else if (config == 6) {
        n = 4;
        L[0] = -L[0].z * L[1] + L[1].z * L[0];
        L[3] = -L[3].z * L[2] + L[2].z * L[3];
    } else if (config == 7) {
        n = 5;
        L[4] = -L[3].z * L[0] + L[0].z * L[3];
        L[3] = -L[3].z * L[2] + L[2].z * L[3];
    } else if (config == 8) {
        n = 3;
        vec3 c30 = -L[0].z * L[3] + L[3].z * L[0];
        L[0] = -L[2].z * L[3] + L[3].z * L[2];
        L[1] = L[3];
        L[2] = c30;
    } else if (config == 9) {
        n = 4;
        L[1] = -L[1].z * L[0] + L[0].z * L[1];
        L[2] = -L[2].z * L[3] + L[3].z * L[2];
    } else if (config == 10) {
        n = 0;
    } else if (config == 11) {
        n = 5;
        L[4] = L[3];
        L[3] = -L[2].z * L[3] + L[3].z * L[2];
        L[2] = -L[2].z * L[1] + L[1].z * L[2];
    } else if (config == 12) {
        n = 4;
        L[1] = -L[1].z * L[2] + L[2].z * L[1];
        L[0] = -L[0].z * L[3] + L[3].z * L[0];
    } else if (config == 13) {
        n = 5;
        L[4] = L[3];
        L[3] = L[2];
        L[2] = -L[1].z * L[2] + L[2].z * L[1];
        L[1] = -L[1].z * L[0] + L[0].z * L[1];
    } else if (config == 14) {
        n = 5;
        L[4] = -L[0].z * L[3] + L[3].z * L[0];
        L[0] = -L[0].z * L[1] + L[1].z * L[0];
    } else if (config == 15) {
        n = 4;
    }
    if (n == 3) { L[3] = L[0]; }
    if (n == 4) { L[4] = L[0]; }
    return n;
}

float ltc_polygon_form_factor(vec3 L[5], int n) {
    vec3 v0 = safe_unit(L[0]);
    vec3 v1 = safe_unit(L[1]);
    vec3 v2 = safe_unit(L[2]);
    if (n == 3) {
        vec3 sum = integrate_edge_vec(v0, v1) + integrate_edge_vec(v1, v2) + integrate_edge_vec(v2, v0);
        return max(abs(sum.z) * (1.0 / 6.28318530718), 0.0);
    }
    vec3 v3 = safe_unit(L[3]);
    if (n == 4) {
        vec3 sum = integrate_edge_vec(v0, v1) + integrate_edge_vec(v1, v2)
                 + integrate_edge_vec(v2, v3) + integrate_edge_vec(v3, v0);
        return max(abs(sum.z) * (1.0 / 6.28318530718), 0.0);
    }
    vec3 v4 = safe_unit(L[4]);
    vec3 sum = integrate_edge_vec(v0, v1) + integrate_edge_vec(v1, v2)
             + integrate_edge_vec(v2, v3) + integrate_edge_vec(v3, v4)
             + integrate_edge_vec(v4, v0);
    return max(abs(sum.z) * (1.0 / 6.28318530718), 0.0);
}

vec3 eval_rect_area_light(
    vec3 world_pos,
    vec3 n,
    vec3 view,
    float nv,
    vec3 diffuse,
    vec3 f0,
    float rough,
    vec3 light_pos,
    vec3 light_dir,
    vec3 light_right,
    vec3 light_up,
    float width,
    float height,
    float range,
    vec3 radiance
) {
    vec3 to_p = world_pos - light_pos;
    if (dot(to_p, light_dir) <= 0.0) {
        return vec3(0.0);
    }
    vec3 r_axis = safe_unit(light_right);
    vec3 u_axis = safe_unit(light_up);
    float hw = max(width * 0.5, 1e-4);
    float hh = max(height * 0.5, 1e-4);

    float win = 1.0;
    if (range > 0.0) {
        float cx = clamp(dot(to_p, r_axis), -hw, hw);
        float cy = clamp(dot(to_p, u_axis), -hh, hh);
        float d_rect = length(to_p - r_axis * cx - u_axis * cy);
        float r_eff = range + length(vec2(hw, hh));
        float ratio = d_rect / max(r_eff, 1.0);
        float r2 = ratio * ratio;
        float w_r = max(1.0 - r2 * r2, 0.0);
        win = w_r * w_r;
        if (win <= 1e-5) { return vec3(0.0); }
    }

    vec3 ex = r_axis * hw;
    vec3 ey = u_axis * hh;
    vec3 q0 = (light_pos - ex - ey) - world_pos;
    vec3 q1 = (light_pos + ex - ey) - world_pos;
    vec3 q2 = (light_pos + ex + ey) - world_pos;
    vec3 q3 = (light_pos - ex + ey) - world_pos;

    vec3 T1 = view - n * dot(view, n);
    if (dot(T1, T1) < 1e-8) {
        T1 = abs(n.y) < 0.99 ? cross(vec3(0.0, 1.0, 0.0), n) : cross(vec3(1.0, 0.0, 0.0), n);
    }
    T1 = safe_unit(T1);
    vec3 T2 = cross(n, T1);

    vec3 L_diff[5];
    L_diff[0] = vec3(dot(q0, T1), dot(q0, T2), dot(q0, n));
    L_diff[1] = vec3(dot(q1, T1), dot(q1, T2), dot(q1, n));
    L_diff[2] = vec3(dot(q2, T1), dot(q2, T2), dot(q2, n));
    L_diff[3] = vec3(dot(q3, T1), dot(q3, T2), dot(q3, n));
    L_diff[4] = L_diff[0];

    int n_verts = clip_quad_to_horizon(L_diff);
    if (n_verts == 0) {
        return vec3(0.0);
    }
    float diff_ff = ltc_polygon_form_factor(L_diff, n_verts);

    float s_ang = sqrt(max(1.0 - nv * nv, 0.0));
    float s_dom = s_ang * (1.0 - rough * rough);
    float c_dom = sqrt(max(1.0 - s_dom * s_dom, 0.04));
    float lobe_w = clamp(rough * rough * 0.78 + rough * 0.22, 0.045, 1.0);
    float inv_w = 1.0 / lobe_w;

    vec3 L_spec[5];
    L_spec[0] = vec3(inv_w * (c_dom * L_diff[0].x + s_dom * L_diff[0].z), inv_w * L_diff[0].y, L_diff[0].z);
    L_spec[1] = vec3(inv_w * (c_dom * L_diff[1].x + s_dom * L_diff[1].z), inv_w * L_diff[1].y, L_diff[1].z);
    L_spec[2] = vec3(inv_w * (c_dom * L_diff[2].x + s_dom * L_diff[2].z), inv_w * L_diff[2].y, L_diff[2].z);
    if (n_verts >= 4) {
        L_spec[3] = vec3(inv_w * (c_dom * L_diff[3].x + s_dom * L_diff[3].z), inv_w * L_diff[3].y, L_diff[3].z);
    }
    if (n_verts == 5) {
        L_spec[4] = vec3(inv_w * (c_dom * L_diff[4].x + s_dom * L_diff[4].z), inv_w * L_diff[4].y, L_diff[4].z);
    }
    float spec_ff = ltc_polygon_form_factor(L_spec, n_verts);

    vec2 brdf = env_brdf(rough, nv);
    vec3 spec_col = f0 * brdf.x + brdf.y;
    return (diffuse * diff_ff + spec_col * spec_ff) * (radiance * win);
}
#endif

#ifndef KOMYO_FS_MTOON_ONLY
vec3 eval_scene_light(
    int idx,
    int spot_shadow_idx,
#ifdef KOMYO_FS_POINT_SHADOW
    int point_shadow_idx,
#endif
    inout bool used_dir_shadow,
    vec3 world_pos,
    vec3 n,
    vec3 n_geo,
    vec3 view,
    float nv,
    float cc_nv,
    vec3 diffuse,
    vec3 diff_pi,
    vec3 f0,
    float rough,
    float a,
    float a2,
    float k_vis,
    float inv_nv_vis,
    bool simple_pbr,
    float aniso,
    vec3 t_aniso,
    vec3 b_aniso,
    float at,
    float ab,
    float cc,
    float cc_rough,
    float cc_a,
    vec3 sheen_col,
    float has_sheen,
    float sheen_rough
) {
    vec4 r0 = texelFetch(u_light_tex, ivec2(idx, 0), 0);
    if (r0.w < 0.0) {
        vec3 to_light = r0.xyz - world_pos;
        float d2 = dot(to_light, to_light);
        float range = -r0.w;
        float range2 = range * range;
        if (d2 >= range2) {
            return vec3(0.0);
        }
        float ndl_raw = dot(n, to_light);
        if (ndl_raw <= 0.0 && cc <= 0.0) {
            return vec3(0.0);
        }
        float r2_dist = d2 / max(range2, 1e-6);
        float win = 1.0 - r2_dist * r2_dist;
        float atten = (win * win) / (d2 + 1.0);
        if (atten <= 1e-5) {
            return vec3(0.0);
        }
        float inv_dist = inversesqrt(max(d2, 1e-10));
        vec3 l_dir = to_light * inv_dist;
#ifdef KOMYO_FS_POINT_SHADOW
        if (idx == point_shadow_idx) {
            atten *= point_visibility(world_pos, n, l_dir);
            if (atten <= 1e-5) {
                return vec3(0.0);
            }
        }
#endif
        vec4 r2 = texelFetch(u_light_tex, ivec2(idx, 2), 0);
        vec3 radiance = r2.rgb * (r2.w * atten);
        if (simple_pbr) {
            float nl = clamp(ndl_raw * inv_dist, 0.0, 1.0);
            vec3 h = safe_unit(view + l_dir);
            float nh = clamp(dot(n, h), 0.0, 1.0);
            float vh = clamp(dot(view, h), 0.0, 1.0);
            float den = nh * nh * (a2 - 1.0) + 1.0;
            float distribution = a2 / (3.141593 * den * den + 0.000001);
            float vis = inv_nv_vis / mix(nl, 1.0, k_vis);
            float ovh = 1.0 - vh;
            float ovh2 = ovh * ovh;
            vec3 fresnel = f0 + (1.0 - f0) * (ovh2 * ovh2 * ovh);
            return (diff_pi * (1.0 - fresnel) + distribution * vis * fresnel) * (nl * radiance);
        }
        return eval_direct_pbr(
            n, n_geo, view, l_dir, nv, cc_nv, diffuse, f0, rough, a,
            aniso, t_aniso, b_aniso, at, ab,
            cc, cc_rough, cc_a, sheen_col, has_sheen, sheen_rough, radiance
        );
    }
    vec4 r1 = texelFetch(u_light_tex, ivec2(idx, 1), 0);
    int kind = int(r0.w + 0.5);
#ifdef KOMYO_FS_AREA_LIGHTS
    if (kind == 3) {
        if (dot(world_pos - r0.xyz, r1.xyz) <= 0.0) {
            return vec3(0.0);
        }
        vec4 r2 = texelFetch(u_light_tex, ivec2(idx, 2), 0);
        vec4 r3 = texelFetch(u_light_tex, ivec2(idx, 3), 0);
        vec4 r4 = texelFetch(u_light_tex, ivec2(idx, 4), 0);
        vec4 r5 = texelFetch(u_light_tex, ivec2(idx, 5), 0);
        return eval_rect_area_light(
            world_pos, n, view, nv, diffuse, f0, rough,
            r0.xyz, r1.xyz, r4.xyz, r5.xyz, r3.z, r3.w, r1.w,
            r2.rgb * r2.w
        );
    }
#endif
    vec3 l_dir;
    float atten = 1.0;
    if (kind == 0) {
        l_dir = safe_unit(-r1.xyz);
        if ((spot_shadow_idx < 0 || u_clip_shadow.w > 1.5) && !used_dir_shadow) {
            atten = visibility_csm(world_pos, n_geo, l_dir);
            used_dir_shadow = true;
        }
    } else {
        vec3 to_light = r0.xyz - world_pos;
        float d2 = dot(to_light, to_light);
        float range = max(r1.w, 1e-3);
        float range2 = range * range;
        if (d2 >= range2) {
            return vec3(0.0);
        }
        float inv_dist = inversesqrt(max(d2, 1e-10));
        l_dir = to_light * inv_dist;
        float r2_dist = d2 / range2;
        float win = max(1.0 - r2_dist * r2_dist, 0.0);
        atten = (win * win) / (d2 + 1.0);
        if (kind == 2) {
            vec4 r3 = texelFetch(u_light_tex, ivec2(idx, 3), 0);
            float cos_theta = dot(-l_dir, safe_unit(r1.xyz));
            float cos_in = r3.x;
            float cos_out = r3.y;
            float t = clamp((cos_theta - cos_out) / max(cos_in - cos_out, 1e-4), 0.0, 1.0);
            atten *= t * t * (3.0 - 2.0 * t);
            if (idx == spot_shadow_idx) {
                atten *= visibility_spot(world_pos, n_geo, l_dir);
            }
        }
    }
    if (atten <= 1e-5) {
        return vec3(0.0);
    }
    vec4 r2 = texelFetch(u_light_tex, ivec2(idx, 2), 0);
    vec3 radiance = r2.rgb * (r2.w * atten);
    return eval_direct_pbr(
        n, n_geo, view, l_dir, nv, cc_nv, diffuse, f0, rough, a,
        aniso, t_aniso, b_aniso, at, ab,
        cc, cc_rough, cc_a, sheen_col, has_sheen, sheen_rough, radiance
    );
}
#endif

#ifdef KOMYO_KSL
// __KSL_FRAGMENT_FN__
#endif

void main() {
    vec4 albedo = texture(u_base_map, uv_xform(v_uv, 0));
    vec3 color = albedo.rgb * u_base.rgb * v_color.rgb;
    float alpha = u_base.a * v_color.a * albedo.a;
#ifdef KOMYO_FS_NORMAL_MAP
    vec3 px = vec3(0.0);
    vec3 py = vec3(0.0);
    vec2 tx = vec2(0.0);
    vec2 ty = vec2(0.0);
    vec3 bump = vec3(0.0, 0.0, 1.0);
    bool faceted = dot(v_normal, v_normal) < 1e-16;
    if (u_options_m.w > 0.0 || faceted) {
        px = dFdx(v_world);
        py = dFdy(v_world);
    }
    if (u_options_m.w > 0.0) {
        vec2 normal_uv = uv_xform(v_uv, 2);
        tx = dFdx(normal_uv);
        ty = dFdy(normal_uv);
        bump = texture(u_normal_map, normal_uv).xyz * 2.0 - 1.0;
    }
#endif
    vec3 glow = vec3(0.0);
    if (dot(u_emission.xyz, u_emission.xyz) > 0.0) {
        glow = u_emission.xyz * texture(u_emissive_map, uv_xform(v_uv, 6)).rgb;
    }
    vec3 view = safe_unit(u_eye.xyz - v_world);
#ifdef KOMYO_FS_NORMAL_MAP
    vec3 n = safe_unit(faceted ? cross(py, px) : v_normal);
#else
    vec3 n = safe_unit(v_normal);
#endif
    bool facing = gl_FrontFacing == (v_handed > 0.0);
    if (u_clip_shadow.x > 0.5) {
        for (int i = 0; i < 4; i++) {
            if (float(i) < u_clip_shadow.x && dot(v_world, u_clip_planes[i].xyz) + u_clip_planes[i].w < 0.0) {
                discard;
            }
        }
    }
    if (alpha < u_options_m.z || (u_flags.z < 0.5 && !facing) || (u_flags.z > 1.5 && facing)) { discard; }
#ifndef KOMYO_KSL
    if (u_flags.x > 0.5 && u_eye.w != 3.0) {
        vec3 unlit_rgb = color + glow;
        if (u_ambient_gnd.w > 0.5) {
            unlit_rgb = apply_fog(unlit_rgb, v_world);
        }
        emit_fragment(unlit_rgb, alpha, v_world);
        return;
    }
#endif
    if (dot(n, view) < 0.0) { n = -n; }
    vec3 n_geo = n;
#ifdef KOMYO_FS_NORMAL_MAP
    if (u_options_m.w > 0.0) {
        vec3 q = cross(py, n);
        vec3 r = cross(n, px);
        vec3 tangent = q * tx.x + r * ty.x;
        vec3 bitangent = q * tx.y + r * ty.y;
        float strength = u_emission.w * inversesqrt(max(1e-20, max(dot(tangent, tangent), dot(bitangent, bitangent))));
        n = safe_unit(n * bump.z + strength * (tangent * bump.x + bitangent * bump.y));
    }
#endif
#if defined(KOMYO_FS_STYLIZED) || defined(KOMYO_FS_MTOON)
    int style_mode = int(u_phys5.w + 0.5);
#endif
#ifdef KOMYO_FS_STYLIZED
    if (style_mode == 4) {
        float cutoff = clamp(u_stylized.x, 0.0, 1.0);
        float n_val = fbm3d(v_world * 3.0 + vec3(0.0, u_stylized.y * 0.15, 0.0));
        if (n_val < cutoff) { discard; }
        float edge = 1.0 - smoothstep(cutoff, cutoff + 0.09, n_val);
        vec3 edge_col = mix(vec3(1.0, 0.35, 0.05), vec3(0.15, 0.92, 1.0), fract(u_stylized.y * 0.25));
        glow += edge_col * (edge * 3.6);
    }
    if (style_mode == 3) {
        float tw = u_stylized.y * 2.2;
        float amp = max(u_stylized.x, 0.1) * 0.32;
        vec2 wp = v_world.xz * 4.5 + v_world.xy * 1.1;
        float dx = cos(wp.x * 1.7 + tw) * 0.5
            + cos(wp.x * 3.3 - wp.y * 2.1 + tw * 1.4) * 0.3
            + sin(wp.x * 6.1 + wp.y * 5.2 - tw * 1.9) * 0.2;
        float dz = sin(wp.y * 1.9 - tw * 1.1) * 0.5
            + sin(wp.y * 3.7 + wp.x * 2.3 + tw * 1.3) * 0.3
            + cos(wp.y * 6.4 - wp.x * 4.9 + tw * 2.1) * 0.2;
        n = safe_unit(n + vec3(dx, 0.0, dz) * amp);
    }
#endif
#ifndef KOMYO_FS_MTOON_ONLY
    float rough = clamp(u_options_m.y, 0.065, 1.0);
    float metal = clamp(u_options_m.x, 0.0, 1.0);
    if (u_flags.w > 0.5) {
        vec4 mr = texture(u_mr_map, uv_xform(v_uv, 4));
        rough = clamp(mr.g * u_options_m.y, 0.065, 1.0);
        metal = clamp(mr.b * u_options_m.x, 0.0, 1.0);
    }
#ifdef KOMYO_FS_STYLIZED
    if (style_mode == 3) {
        rough = min(rough, 0.14);
    }
#endif
#endif
#ifdef KOMYO_KSL
    bool ksl_discard = false;
    ksl_eval_surface(
        v_local_pos, v_world, n, view, v_uv, v_color,
        u_time, u_custom_p0, u_custom_p1,
        color, glow, rough, metal, alpha, ksl_discard
    );
    if (ksl_discard) { discard; }
    rough = clamp(rough, 0.04, 1.0);
    metal = clamp(metal, 0.0, 1.0);
    alpha = clamp(alpha, 0.0, 1.0);
    if (u_flags.x > 0.5 && u_eye.w != 3.0) {
        vec3 unlit_rgb = color + glow;
        if (u_ambient_gnd.w > 0.5) {
            unlit_rgb = apply_fog(unlit_rgb, v_world);
        }
        emit_fragment(unlit_rgb, alpha, v_world);
        return;
    }
#endif
    float nv = max(0.001, clamp(dot(n, view), 0.0, 1.0));
#ifndef KOMYO_FS_MTOON_ONLY
    float a = rough * rough;
#endif
    bool legacy_lit = u_light_meta.w > 0.5;
    bool has_phys = u_phys2.w > 0.5;
    bool has_hdr = u_hdr_env_params.x > 0.5;
    bool has_pmrem = u_hdr_env_params.x > 2.5;

#if defined(KOMYO_FS_LEGACY_FAST) && !defined(KOMYO_KSL) && !defined(KOMYO_FS_MTOON_ONLY)
    if (legacy_lit && !has_phys && !has_hdr) {
        vec3 l = u_sun.xyz;
        vec3 h = safe_unit(view + l);
        float nl = clamp(dot(n, l), 0.0, 1.0);
        float nh = clamp(dot(n, h), 0.0, 1.0);
        float vh = clamp(dot(view, h), 0.0, 1.0);
        float shadow = visibility_csm(v_world, n_geo, l);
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
        vec3 out_rgb = result + glow;
        if (u_ambient_gnd.w > 0.5) {
            out_rgb = apply_fog(out_rgb, v_world);
        }
        emit_fragment(out_rgb, alpha, v_world);
        return;
    }
#endif

    float ao = 1.0;
#ifndef KOMYO_FS_MTOON_ONLY
    if (u_phys2.z > 0.5) {
        vec3 q = vec3(v_uv, 1.0);
        vec2 occ_uv = vec2(dot(u_occ_uv[0].xyz, q), dot(u_occ_uv[1].xyz, q));
        ao = mix(1.0, texture(u_occlusion_map, occ_uv).r, u_phys2.y);
    }
#endif

#ifdef KOMYO_FS_STYLIZED
    if (style_mode == 1) {
        vec3 l_dir = u_sun.xyz;
        if (!legacy_lit && int(u_light_meta.x + 0.5) > 0) {
            vec4 l0_p = texelFetch(u_light_tex, ivec2(0, 0), 0);
            vec4 l0_d = texelFetch(u_light_tex, ivec2(0, 1), 0);
            int k0 = int(l0_p.w + 0.5);
            l_dir = k0 == 0 ? safe_unit(-l0_d.xyz) : safe_unit(l0_p.xyz - v_world);
        }
        float bands = clamp(floor(u_stylized.x * 5.0 + 2.0), 2.0, 6.0);
        float nl = clamp(dot(n, l_dir), 0.0, 1.0);
        float stepped = floor(nl * bands + 0.35) / bands;
        vec3 h_t = safe_unit(view + l_dir);
        float cel_spec = smoothstep(0.90, 0.94, clamp(dot(n, h_t), 0.0, 1.0));
        float toon_rim = smoothstep(0.55, 0.72, 1.0 - nv);
        float ink_edge = smoothstep(0.14, 0.24, nv);
        vec3 toon_rgb = mix(
            color * 0.08,
            color * mix(vec3(0.30, 0.28, 0.44), vec3(1.22, 1.16, 1.04), stepped) * ao
                + vec3(0.55) * cel_spec
                + vec3(0.45, 0.74, 1.0) * (toon_rim * 0.65),
            ink_edge
        ) + glow;
        if (u_ambient_gnd.w > 0.5) {
            toon_rgb = apply_fog(toon_rgb, v_world);
        }
        emit_fragment(toon_rgb, alpha, v_world);
        return;
    }

    if (style_mode == 2) {
        float freq = mix(16.0, 52.0, clamp(u_stylized.x, 0.0, 1.0));
        float scan = 0.5 + 0.5 * sin(v_world.y * freq - u_stylized.y * 8.0);
        float fine = 0.78 + 0.22 * sin(gl_FragCoord.y * 1.5 + u_stylized.y * 12.0);
        float holo_fres = pow(1.0 - nv, 2.2);
        vec3 holo_tint = max(color, vec3(0.08, 0.58, 0.98));
        vec3 holo_rgb = holo_tint * (0.28 + 2.5 * holo_fres) * (0.45 + 0.55 * scan) * fine
            + vec3(0.22, 0.88, 1.0) * (holo_fres * 1.65) + glow;
        if (u_ambient_gnd.w > 0.5) {
            holo_rgb = apply_fog(holo_rgb, v_world);
        }
        float holo_alpha = clamp(0.24 + 0.76 * holo_fres * (0.5 + 0.5 * scan), 0.18, 0.96);
        emit_fragment(holo_rgb, alpha * holo_alpha, v_world);
        return;
    }
#endif

#ifdef KOMYO_FS_MTOON
    if (style_mode == 5) {
        vec3 shade_tex = u_flags.w > 0.5 ? texture(u_mr_map, uv_xform(v_uv, 4)).rgb : vec3(1.0);
        vec3 shade_col = color * u_custom_p0.rgb * shade_tex;
        float shift = u_stylized.z;
        float toony = clamp(u_stylized.w, 0.0, 1.0);
        float feather = max(1.0 - toony, 1e-4);
        float inv_2f = 0.5 / feather;

        vec3 mtoon_rgb = vec3(0.0);
        if (legacy_lit) {
            float mode = u_eye.w;
            bool warm = mode == 1.0;
            bool cold = mode == 2.0;
            vec3 key = cold ? vec3(0.78, 0.90, 1.22) : (warm ? vec3(1.25, 0.82, 0.65) : vec3(1.06, 1.02, 0.96));
            float nl = dot(n, u_sun.xyz);
            float ramp = clamp((nl + shift + feather) * inv_2f, 0.0, 1.0);
            float shadow = visibility_csm(v_world, n_geo, u_sun.xyz);
            mtoon_rgb = mix(shade_col, color, ramp * shadow) * key * ao;
        } else {
            int light_count = int(u_light_meta.x + 0.5);
            int spot_shadow_idx = int(floor(u_clip_shadow.z + 0.5));
#ifdef KOMYO_FS_POINT_SHADOW
            int point_shadow_idx = int(floor(u_point_shadow_pos.w + 0.5));
#endif
            bool used_dir_shadow = false;
            int max_l = min(light_count, 8);
            for (int i = 0; i < 8; i++) {
                if (i >= max_l) { break; }
                vec4 r0 = texelFetch(u_light_tex, ivec2(i, 0), 0);
                vec4 r1 = texelFetch(u_light_tex, ivec2(i, 1), 0);
                vec4 r2 = texelFetch(u_light_tex, ivec2(i, 2), 0);
                vec3 l_dir;
                float atten = 1.0;
                float shadow = 1.0;
                if (r0.w < 0.0) {
                    vec3 to_light = r0.xyz - v_world;
                    float d2 = dot(to_light, to_light);
                    float range = -r0.w;
                    float range2 = range * range;
                    if (d2 >= range2) { continue; }
                    float inv_dist = inversesqrt(max(d2, 1e-10));
                    l_dir = to_light * inv_dist;
                    float r2_dist = d2 / max(range2, 1e-6);
                    float win = max(1.0 - r2_dist * r2_dist, 0.0);
                    atten = (win * win) / (d2 + 1.0);
#ifdef KOMYO_FS_POINT_SHADOW
                    if (i == point_shadow_idx) {
                        shadow = point_visibility(v_world, n, l_dir);
                    }
#endif
                } else {
                    int kind = int(r0.w + 0.5);
                    if (kind == 0) {
                        l_dir = safe_unit(-r1.xyz);
                        if ((spot_shadow_idx < 0 || u_clip_shadow.w > 1.5) && !used_dir_shadow) {
                            shadow = visibility_csm(v_world, n_geo, l_dir);
                            used_dir_shadow = true;
                        }
                    } else if (kind == 3) {
                        vec3 to_light = r0.xyz - v_world;
                        float d2 = dot(to_light, to_light);
                        l_dir = to_light * inversesqrt(max(d2, 1e-10));
                        atten = 1.0 / (d2 + 1.0);
                    } else {
                        vec3 to_light = r0.xyz - v_world;
                        float d2 = dot(to_light, to_light);
                        float range = max(r1.w, 1e-3);
                        float range2 = range * range;
                        if (d2 >= range2) { continue; }
                        float inv_dist = inversesqrt(max(d2, 1e-10));
                        l_dir = to_light * inv_dist;
                        float r2_dist = d2 / range2;
                        float win = max(1.0 - r2_dist * r2_dist, 0.0);
                        atten = (win * win) / (d2 + 1.0);
                        if (kind == 2) {
                            vec4 r3 = texelFetch(u_light_tex, ivec2(i, 3), 0);
                            float cos_theta = dot(-l_dir, safe_unit(r1.xyz));
                            float t = clamp((cos_theta - r3.y) / max(r3.x - r3.y, 1e-4), 0.0, 1.0);
                            atten *= t * t * (3.0 - 2.0 * t);
                            if (i == spot_shadow_idx) {
                                shadow = visibility_spot(v_world, n_geo, l_dir);
                            }
                        }
                    }
                }
                if (atten <= 1e-5) { continue; }
                float nl = dot(n, l_dir);
                float ramp = clamp((nl + shift + feather) * inv_2f, 0.0, 1.0);
                mtoon_rgb += mix(shade_col, color, ramp * shadow) * (r2.rgb * (r2.w * atten));
            }
            float amb_i = u_ambient_sky.w;
            float ibl_i = u_light_meta.y;
            float eff_ibl = has_hdr ? (ibl_i > 0.0 ? ibl_i : 1.0) : ibl_i;
            vec3 gi = vec3(0.0);
            if (amb_i > 0.0) {
                gi += mix(u_ambient_gnd.rgb, u_ambient_sky.rgb, n.y * 0.5 + 0.5) * amb_i;
            }
            if (eff_ibl > 0.0) {
                int env_p = int(u_light_meta.z + 0.5);
                gi += has_hdr ? eval_hdr_irradiance(n) : eval_ibl_irradiance(n, env_p) * eff_ibl;
            }
            if (max_l == 0 && amb_i <= 0.0 && eff_ibl <= 0.0) {
                gi = vec3(0.35);
            }
            mtoon_rgb = (mtoon_rgb + shade_col * gi) * ao;
        }
        float rim_power = max(u_custom_p0.w, 0.001);
        float rim_lift = u_custom_p1.w;
        float rim_dot = clamp(1.0 - nv + rim_lift, 0.0, 1.0);
        vec3 rim_term = rim_dot > 1e-5 ? (u_custom_p1.rgb * pow(rim_dot, rim_power)) : vec3(0.0);
        vec3 matcap_term = vec3(0.0);
        if (u_phys2.z > 0.5) {
            vec3 view_dir = safe_unit(u_eye.xyz - v_world);
            vec3 cam_up_ref = abs(view_dir.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
            vec3 cam_r = safe_unit(cross(cam_up_ref, view_dir));
            vec3 cam_u = cross(view_dir, cam_r);
            vec2 mc_uv = vec2(dot(cam_r, n), -dot(cam_u, n)) * 0.495 + 0.5;
            matcap_term = texture(u_occlusion_map, mc_uv).rgb * u_phys5.rgb;
        }
        vec3 out_mtoon = mtoon_rgb + rim_term + matcap_term + glow;
#ifdef KOMYO_MTOON_OUTLINE
        vec3 outline_col = u_phys4.rgb;
        out_mtoon = mix(outline_col, outline_col * max(mtoon_rgb, vec3(0.0)), clamp(u_phys3.w, 0.0, 1.0));
#endif
        if (u_ambient_gnd.w > 0.5) {
            out_mtoon = apply_fog(out_mtoon, v_world);
        }
        emit_fragment(out_mtoon, alpha, v_world);
        return;
    }
#endif

#ifndef KOMYO_FS_MTOON_ONLY
    float ior = clamp(u_phys0.w, 1.0, 2.5);
    float ior_r = (ior - 1.0) / (ior + 1.0);
    float spec_intensity = clamp(u_phys3.w, 0.0, 2.0);
    vec3 spec_col = max(u_phys5.rgb, vec3(0.0));
    vec3 dielectric_f0 = min(vec3(ior_r * ior_r) * spec_col, vec3(1.0)) * spec_intensity;
    vec3 f0 = mix(dielectric_f0, color, metal);
#ifdef KOMYO_FS_PHYS_EXT
    float irid = u_phys2.x;
    vec3 irid_tint = vec3(1.0);
    if (irid > 0.0) {
        float opd = 2.0 * 1.3 * 420.0 * nv;
        vec3 phase = 6.2831853 * opd / vec3(650.0, 510.0, 475.0);
        vec3 spectral = 0.5 + 0.5 * cos(phase + vec3(0.0, 2.094395, 4.18879));
        float irid_fres = mix(0.3, 1.0, (1.0 - nv) * (1.0 - nv));
        f0 = mix(f0, max(f0, spectral * 0.9), irid * irid_fres);
        irid_tint = mix(vec3(1.0), 0.55 + 0.9 * spectral, irid);
    }

    float aniso = clamp(u_phys3.x, 0.0, 1.0);
    vec3 t_aniso = vec3(1.0, 0.0, 0.0);
    vec3 b_aniso = vec3(0.0, 0.0, 1.0);
    float at = a;
    float ab = a;
    vec3 refl_n = n;
    if (aniso > 0.01) {
        vec3 up_ref = abs(n.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        vec3 t_base = safe_unit(cross(up_ref, n));
        vec3 b_base = cross(n, t_base);
        float ca = cos(u_phys3.y);
        float sa = sin(u_phys3.y);
        t_aniso = t_base * ca + b_base * sa;
        b_aniso = -t_base * sa + b_base * ca;
        at = clamp(a * (1.0 + aniso * 2.5), 0.004, 1.0);
        ab = max(a * (1.0 - aniso * 0.8), 0.004);
        vec3 aniso_t = cross(b_aniso, view);
        vec3 aniso_n = safe_unit(cross(aniso_t, b_aniso));
        float bend = aniso * clamp(5.0 * rough, 0.0, 1.0);
        refl_n = safe_unit(mix(n, aniso_n, bend));
    }

    float cc = u_phys0.x;
    float cc_rough = clamp(u_phys0.y, 0.04, 1.0);
    float cc_a = cc_rough * cc_rough;
    float cc_nv = max(0.001, clamp(dot(n_geo, view), 0.0, 1.0));
    vec3 sheen_col = u_phys1.rgb;
    float has_sheen = step(1e-5, dot(sheen_col, sheen_col));
    float sheen_rough = clamp(u_phys1.w, 0.04, 1.0);
    float trans = u_phys0.z;
    vec3 diffuse = color * (1.0 - metal) * (1.0 - trans);
#else
    float aniso = 0.0;
    vec3 t_aniso = vec3(1.0, 0.0, 0.0);
    vec3 b_aniso = vec3(0.0, 0.0, 1.0);
    float at = a;
    float ab = a;
    vec3 refl_n = n;
    float cc = 0.0;
    float cc_rough = 0.04;
    float cc_a = 0.0016;
    float cc_nv = nv;
    vec3 sheen_col = vec3(0.0);
    float has_sheen = 0.0;
    float sheen_rough = 0.04;
    vec3 diffuse = color * (1.0 - metal);
#endif

    vec3 result = vec3(0.0);
    vec3 indirect_irr = vec3(0.0);
    vec3 indirect_spec = vec3(0.0);
    int env_preset = legacy_lit ? 0 : int(u_light_meta.z + 0.5);
    float onv = 1.0 - nv;
    float onv2 = onv * onv;
    float onv5 = onv2 * onv2 * onv;

    if (legacy_lit) {
        float mode = u_eye.w;
        bool warm = mode == 1.0;
        bool cold = mode == 2.0;
        vec3 key = cold ? vec3(0.45, 0.68, 1.28) : (warm ? vec3(1.4, 0.5, 0.2) : vec3(1.0, 0.9, 0.78));
        vec3 sky = cold ? vec3(0.22, 0.38, 0.72) : vec3(0.54, 0.62, 0.79);
        float shadow = visibility_csm(v_world, n_geo, u_sun.xyz);
        float key_gain = has_hdr ? 2.2 : 4.25;
        result += eval_direct_pbr(
            n, n_geo, view, u_sun.xyz, nv, cc_nv, diffuse, f0, rough, a,
            aniso, t_aniso, b_aniso, at, ab,
            cc, cc_rough, cc_a, sheen_col, has_sheen, sheen_rough, shadow * key * key_gain
        );
        if (has_hdr) {
            indirect_irr = eval_hdr_irradiance(n);
            vec2 brdf = env_brdf(rough, nv);
            vec3 FssEss = f0 * brdf.x + brdf.y;
            if (has_pmrem) {
                float Ess = brdf.x + brdf.y;
                float Ems = max(1.0 - Ess, 0.0);
                vec3 Favg = f0 + (1.0 - f0) / 21.0;
                vec3 Fms = FssEss * Favg / max(1.0 - Ems * Favg, vec3(1e-4));
                indirect_spec = sample_pmrem(reflect(-view, refl_n), rough) * FssEss
                    + indirect_irr * (Fms * Ems);
            } else {
                indirect_spec = sample_hdr_env_blur(reflect(-view, refl_n), a * 0.45) * FssEss;
            }
        } else {
            indirect_irr = mix(vec3(0.17, 0.113, 0.105), sky, n.y * 0.5 + 0.5);
            indirect_spec = studio(reflect(-view, refl_n), a * 0.38) * mix(f0, vec3(1.0), onv5);
            float rim = (onv2 * onv) * clamp(dot(n, normalize(vec3(1.0, 1.0, -0.6))), 0.0, 1.0);
            indirect_spec += sky * rim * 0.6;
#ifndef KOMYO_FS_LEGACY_FAST
            if (mode == 3.0) {
                vec3 h_t = safe_unit(view + u_sun.xyz);
                float nl_t = clamp(dot(n, u_sun.xyz), 0.0, 1.0);
                float nh_t = clamp(dot(n, h_t), 0.0, 1.0);
                float level = smoothstep(0.34, 0.38, nl_t * shadow);
                float ink = smoothstep(0.08, 0.15, nv);
                vec3 toon_rgb = mix(
                    vec3(0.008, 0.006, 0.016),
                    color * mix(vec3(0.45, 0.35, 0.55), vec3(1.2, 1.13, 0.97), level)
                        + vec3(0.4) * smoothstep(0.955, 0.97, nh_t) * shadow
                        + vec3(0.85, 0.43, 0.29) * rim,
                    ink
                ) + glow;
                if (u_ambient_gnd.w > 0.5) {
                    toon_rgb = apply_fog(toon_rgb, v_world);
                }
                emit_fragment(toon_rgb, alpha, v_world);
                return;
            }
#endif
        }
    } else {
        int light_count = int(u_light_meta.x + 0.5);
        int spot_shadow_idx = int(floor(u_clip_shadow.z + 0.5));
#ifdef KOMYO_FS_POINT_SHADOW
        int point_shadow_idx = int(floor(u_point_shadow_pos.w + 0.5));
#endif
        bool used_dir_shadow = false;
        bool simple_pbr = true;
#ifdef KOMYO_FS_PHYS_EXT
        simple_pbr = (aniso <= 0.01 && has_sheen <= 0.5 && cc <= 0.0);
#endif
        float a2 = a * a;
        float k_vis = (rough + 1.0) * (rough + 1.0) * 0.125;
        float inv_nv_vis = 0.25 / mix(nv, 1.0, k_vis);
        vec3 diff_pi = diffuse * (1.0 / 3.141593);
#ifdef KOMYO_FS_TILE_LIGHTS
        if (light_count <= 8) {
#endif
            for (int i = 0; i < 8; i++) {
                if (i >= light_count) { break; }
                result += eval_scene_light(
                    i, spot_shadow_idx,
#ifdef KOMYO_FS_POINT_SHADOW
                    point_shadow_idx,
#endif
                    used_dir_shadow,
                    v_world, n, n_geo, view, nv, cc_nv, diffuse, diff_pi, f0, rough, a,
                    a2, k_vis, inv_nv_vis, simple_pbr,
                    aniso, t_aniso, b_aniso, at, ab,
                    cc, cc_rough, cc_a, sheen_col, has_sheen, sheen_rough
                );
            }
#ifdef KOMYO_FS_TILE_LIGHTS
        } else {
            vec2 screen_uv = gl_FragCoord.xy * u_options.xy;
            int tx = clamp(int(screen_uv.x * 24.0), 0, 23);
            int ty = clamp(int((1.0 - screen_uv.y) * 18.0), 0, 17);
            uvec4 tile_mask = texelFetch(u_tile_grid, ivec2(tx, ty), 0);
            for (int w = 0; w < 4; w++) {
                uint bits = tile_mask[w];
                if (bits == 0u) { continue; }
                int base = w * 32;
                for (int iter = 0; iter < 32; iter++) {
                    if (bits == 0u) { break; }
                    uint lsb = bits & (~bits + 1u);
                    int b = int((floatBitsToUint(float(lsb)) >> 23u) - 127u);
                    bits &= bits - 1u;
                    int idx = base + b;
                    if (idx < light_count) {
#ifdef KOMYO_FS_FAST_PT
                        vec4 r0 = texelFetch(u_light_tex, ivec2(idx, 0), 0);
#ifdef KOMYO_FS_POINT_SHADOW
                        bool fast_pt = (r0.w < 0.0 && simple_pbr && idx != point_shadow_idx);
#else
                        bool fast_pt = (r0.w < 0.0 && simple_pbr);
#endif
                        if (fast_pt) {
                            vec3 to_light = r0.xyz - v_world;
                            float d2 = dot(to_light, to_light);
                            float range = -r0.w;
                            float range2 = range * range;
                            if (d2 < range2) {
                                float ndl_raw = dot(n, to_light);
                                if (ndl_raw > 0.0) {
                                    float r2_dist = d2 / max(range2, 1e-6);
                                    float win = 1.0 - r2_dist * r2_dist;
                                    float atten = (win * win) / (d2 + 1.0);
                                    if (atten > 1e-5) {
                                        float inv_dist = inversesqrt(max(d2, 1e-10));
                                        vec3 l_dir = to_light * inv_dist;
                                        float nl = clamp(ndl_raw * inv_dist, 0.0, 1.0);
                                        vec3 h = safe_unit(view + l_dir);
                                        float nh = clamp(dot(n, h), 0.0, 1.0);
                                        float vh = clamp(dot(view, h), 0.0, 1.0);
                                        float den = nh * nh * (a2 - 1.0) + 1.0;
                                        float distribution = a2 / (3.141593 * den * den + 0.000001);
                                        float vis = inv_nv_vis / mix(nl, 1.0, k_vis);
                                        float ovh = 1.0 - vh;
                                        float ovh2 = ovh * ovh;
                                        vec3 fresnel = f0 + (1.0 - f0) * (ovh2 * ovh2 * ovh);
                                        vec4 r2 = texelFetch(u_light_tex, ivec2(idx, 2), 0);
                                        result += (diff_pi * (1.0 - fresnel) + distribution * vis * fresnel) * (nl * r2.w * atten * r2.rgb);
                                    }
                                }
                            }
                        } else {
#endif
                            result += eval_scene_light(
                                idx, spot_shadow_idx,
#ifdef KOMYO_FS_POINT_SHADOW
                                point_shadow_idx,
#endif
                                used_dir_shadow,
                                v_world, n, n_geo, view, nv, cc_nv, diffuse, diff_pi, f0, rough, a,
                                a2, k_vis, inv_nv_vis, simple_pbr,
                                aniso, t_aniso, b_aniso, at, ab,
                                cc, cc_rough, cc_a, sheen_col, has_sheen, sheen_rough
                            );
#ifdef KOMYO_FS_FAST_PT
                        }
#endif
                    }
                }
            }
        }
#endif
        float ibl_i = u_light_meta.y;
        float amb_i = u_ambient_sky.w;
        float eff_ibl = has_hdr ? (ibl_i > 0.0 ? ibl_i : 1.0) : ibl_i;
        if (amb_i > 0.0) {
            // Physical Lambertian hemisphere irradiance (1 / PI matches Three.js HemisphereLight + BRDF_Lambert).
            indirect_irr += mix(u_ambient_gnd.rgb, u_ambient_sky.rgb, n.y * 0.5 + 0.5)
                * (amb_i * (1.0 / 3.14159265));
        }
        if (eff_ibl > 0.0) {
            vec3 ibl_irr = has_hdr
                ? (eval_hdr_irradiance(n) * eff_ibl)
                : (eval_ibl_irradiance(n, env_preset) * eff_ibl);
            indirect_irr += ibl_irr;
            vec2 brdf = env_brdf(rough, nv);
            vec3 FssEss = f0 * brdf.x + brdf.y;
            if (has_pmrem) {
                float Ess = brdf.x + brdf.y;
                float Ems = max(1.0 - Ess, 0.0);
                vec3 Favg = f0 + (1.0 - f0) / 21.0;
                vec3 Fms = FssEss * Favg / max(1.0 - Ems * Favg, vec3(1e-4));
                indirect_spec += (sample_pmrem(reflect(-view, refl_n), rough) * (FssEss * eff_ibl))
                    + ibl_irr * (Fms * Ems);
            } else if (has_hdr) {
                indirect_spec += sample_hdr_env_blur(reflect(-view, refl_n), a * 0.45) * (FssEss * eff_ibl);
            } else {
                indirect_spec += eval_ibl_env(reflect(-view, refl_n), a * 0.45, env_preset) * FssEss * eff_ibl;
            }
        }
        if (amb_i <= 0.0 && eff_ibl <= 0.0) {
            indirect_irr = mix(vec3(0.03, 0.03, 0.04), vec3(0.07, 0.08, 0.11), n.y * 0.5 + 0.5);
        }
    }

    vec3 indirect_diff = indirect_irr * diffuse;
#ifdef KOMYO_FS_PHYS_EXT
    if (irid > 0.0) {
        indirect_spec *= irid_tint;
    }
    if (cc > 0.0) {
        float occ = 1.0 - cc_nv;
        float occ2 = occ * occ;
        float f_cc_v = 0.04 + 0.96 * (occ2 * occ2 * occ);
        float cc_scale = has_hdr ? 1.0 : (legacy_lit ? 1.0 : max(u_light_meta.y, 0.55));
        vec3 cc_env = has_pmrem
            ? sample_pmrem(reflect(-view, n_geo), cc_rough)
            : eval_ibl_env(reflect(-view, n_geo), cc_a * 0.35, env_preset);
        indirect_spec = indirect_spec * (1.0 - cc * f_cc_v)
            + cc_env * (f_cc_v * cc * cc_scale);
        indirect_diff *= (1.0 - cc * f_cc_v);
    }
    if (has_sheen > 0.5) {
        indirect_spec += sheen_col * (onv2 * sqrt(onv)) * mix(0.45, 1.0, sheen_rough) * max(indirect_irr, vec3(0.28));
    }
#endif
#ifdef KOMYO_FS_STYLIZED
    if (style_mode == 3) {
        float f_water = 0.02 + 0.98 * onv5;
        vec3 water_refl = eval_ibl_env(reflect(-view, n), 0.04, env_preset) * f_water;
        indirect_spec += water_refl * 0.85;
        indirect_diff *= vec3(0.35, 0.78, 0.92);
    }
#endif

    result += (indirect_diff + indirect_spec) * ao;

#ifdef KOMYO_FS_PHYS_EXT
    if (trans > 0.005) {
        vec3 refr = refract(-view, n, 1.0 / ior);
        if (dot(refr, refr) < 1e-4) {
            refr = reflect(-view, n);
        }
        vec2 screen_uv = gl_FragCoord.xy * u_options.xy;
        float geom_thick = u_phys3.z > 0.001 ? u_phys3.z : 0.25;
        vec4 refr_clip = u_vp * vec4(v_world + refr * geom_thick, 1.0);
        vec2 uv_delta = vec2(0.0);
        if (abs(refr_clip.w) > 1e-4) {
            vec2 proj_uv = (refr_clip.xy / refr_clip.w) * 0.5 + 0.5;
            uv_delta = clamp(proj_uv - screen_uv, vec2(-0.35), vec2(0.35));
        }
        vec2 uv_min = u_options.xy * 0.5;
        vec2 uv_max = vec2(1.0) - uv_min;
        float disp = clamp((ior - 1.0) * 0.11 * (1.0 - rough * 2.5), 0.0, 0.075);
        vec2 uv_r = clamp(screen_uv + uv_delta * (1.0 - disp), uv_min, uv_max);
        vec2 uv_g = clamp(screen_uv + uv_delta, uv_min, uv_max);
        vec2 uv_b = clamp(screen_uv + uv_delta * (1.0 + disp), uv_min, uv_max);
        float lod = rough * 4.5;
        vec4 tap_r = textureLod(u_refraction_map, uv_r, lod);
        vec4 tap_g = textureLod(u_refraction_map, uv_g, lod);
        vec4 tap_b = textureLod(u_refraction_map, uv_b, lod);
        vec3 bg_rgb = vec3(tap_r.r, tap_g.g, tap_b.b);
        if (u_options.z > 0.5) {
            bg_rgb = pow(max(bg_rgb, vec3(0.0)), vec3(2.2));
        }
        float bg_a = clamp(tap_g.a, 0.0, 1.0);
        int sky_mode = int(u_fog_params.w + 0.5);
        vec3 env_refr;
        if (sky_mode == 4) {
            env_refr = u_sky_color.rgb;
        } else if (sky_mode == 0) {
            env_refr = vec3(0.012, 0.014, 0.022);
        } else {
            float t_scale = has_hdr ? 1.0 : (legacy_lit ? 1.0 : max(u_light_meta.y, 0.7));
            env_refr = has_pmrem
                ? sample_pmrem(refr, rough * 0.65)
                : eval_ibl_env(refr, a * 0.45, env_preset) * t_scale;
        }
        vec3 behind_col = bg_rgb + env_refr * (1.0 - bg_a);
        vec3 absorption = exp(-u_phys3.z * (vec3(1.0) - u_phys4.rgb) / max(u_phys4.w, 0.05));
        float f_glass = dielectric_f0.x + (1.0 - dielectric_f0.x) * onv5;
        vec3 refr_col = behind_col * color * absorption * (1.0 - f_glass) * (1.0 - metal) * trans;
        result += refr_col;
    }
#endif

    vec3 final_rgb = result + glow;
    if (u_ambient_gnd.w > 0.5) {
        final_rgb = apply_fog(final_rgb, v_world);
    }
    emit_fragment(final_rgb, alpha, v_world);
#endif
}
";

// Fast opaque smooth PBR shaders (no discard, early-Z enabled, no dFdx/dFdy,
// no normal/mr/emissive maps, zero pow/exp, linear output).
#[cfg(feature = "extras")]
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

#[cfg(feature = "extras")]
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
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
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

#[cfg(feature = "extras")]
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
    vec4 u_joints[768];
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
invariant gl_Position;
vec3 safe_unit(vec3 v) { return v * inversesqrt(max(1e-22, dot(v, v))); }
void main() {
    int j0 = int(a_joints.x) * 3;
    vec4 r0 = u_joints[j0], r1 = u_joints[j0 + 1], r2 = u_joints[j0 + 2];
    if (a_weights.y > 0.0) {
        int j1 = int(a_joints.y) * 3;
        r0 = r0 * a_weights.x + u_joints[j1] * a_weights.y;
        r1 = r1 * a_weights.x + u_joints[j1 + 1] * a_weights.y;
        r2 = r2 * a_weights.x + u_joints[j1 + 2] * a_weights.y;
        if (a_weights.z > 0.0) {
            int j2 = int(a_joints.z) * 3;
            r0 += u_joints[j2] * a_weights.z;
            r1 += u_joints[j2 + 1] * a_weights.z;
            r2 += u_joints[j2 + 2] * a_weights.z;
            if (a_weights.w > 0.0) {
                int j3 = int(a_joints.w) * 3;
                r0 += u_joints[j3] * a_weights.w;
                r1 += u_joints[j3 + 1] * a_weights.w;
                r2 += u_joints[j3 + 2] * a_weights.w;
            }
        }
    }
    vec4 p4 = vec4(a_pos, 1.0);
    vec3 posed_p = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
#ifdef KOMYO_SKIN_COFACTOR
    vec3 a = vec3(r0.x, r1.x, r2.x);
    vec3 b = vec3(r0.y, r1.y, r2.y);
    vec3 c = vec3(r0.z, r1.z, r2.z);
    vec3 sizes = max(max(abs(a), abs(b)), abs(c));
    float scale = max(max(sizes.x, sizes.y), sizes.z);
    float divisor = scale > 0.0 ? scale : 1.0;
    a /= divisor; b /= divisor; c /= divisor;
    mat3 cof = mat3(cross(b, c), cross(c, a), cross(a, b));
    float det = dot(a, cof[0]);
    vec3 n = det != 0.0 ? (cof * a_normal) * sign(det) : mat3(a, b, c) * a_normal;
    float mag = max(max(abs(n.x), abs(n.y)), abs(n.z));
    vec3 posed_n = mag > 0.0 ? safe_unit(n / mag) : a_normal;
#else
    vec3 nn = vec3(dot(r0.xyz, a_normal), dot(r1.xyz, a_normal), dot(r2.xyz, a_normal));
    vec3 posed_n = dot(nn, nn) > 1e-18 ? safe_unit(nn) : a_normal;
#endif

    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 p = model * vec4(posed_p, 1.0);
    gl_Position = u_vp * p;
    v_world = p.xyz;
    v_normal = mat3(a_nx.xyz, a_ny.xyz, a_nz.xyz) * posed_n;
}
";

#[cfg(feature = "extras")]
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
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
};
layout(std140) uniform JointBlock {
    vec4 u_joints[768];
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
invariant gl_Position;
vec3 safe_unit(vec3 v) { return v * inversesqrt(max(1e-22, dot(v, v))); }
void main() {
    int j0 = int(a_joints.x) * 3;
    vec4 r0 = u_joints[j0], r1 = u_joints[j0 + 1], r2 = u_joints[j0 + 2];
    if (a_weights.y > 0.0) {
        int j1 = int(a_joints.y) * 3;
        r0 = r0 * a_weights.x + u_joints[j1] * a_weights.y;
        r1 = r1 * a_weights.x + u_joints[j1 + 1] * a_weights.y;
        r2 = r2 * a_weights.x + u_joints[j1 + 2] * a_weights.y;
        if (a_weights.z > 0.0) {
            int j2 = int(a_joints.z) * 3;
            r0 += u_joints[j2] * a_weights.z;
            r1 += u_joints[j2 + 1] * a_weights.z;
            r2 += u_joints[j2 + 2] * a_weights.z;
            if (a_weights.w > 0.0) {
                int j3 = int(a_joints.w) * 3;
                r0 += u_joints[j3] * a_weights.w;
                r1 += u_joints[j3 + 1] * a_weights.w;
                r2 += u_joints[j3 + 2] * a_weights.w;
            }
        }
    }
    vec4 p4 = vec4(a_pos, 1.0);
    vec3 posed_p = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
#ifdef KOMYO_SKIN_COFACTOR
    vec3 a = vec3(r0.x, r1.x, r2.x);
    vec3 b = vec3(r0.y, r1.y, r2.y);
    vec3 c = vec3(r0.z, r1.z, r2.z);
    vec3 sizes = max(max(abs(a), abs(b)), abs(c));
    float scale = max(max(sizes.x, sizes.y), sizes.z);
    float divisor = scale > 0.0 ? scale : 1.0;
    a /= divisor; b /= divisor; c /= divisor;
    mat3 cof = mat3(cross(b, c), cross(c, a), cross(a, b));
    float det = dot(a, cof[0]);
    vec3 n = det != 0.0 ? (cof * a_normal) * sign(det) : mat3(a, b, c) * a_normal;
    float mag = max(max(abs(n.x), abs(n.y)), abs(n.z));
    vec3 posed_n = mag > 0.0 ? safe_unit(n / mag) : a_normal;
#else
    vec3 nn = vec3(dot(r0.xyz, a_normal), dot(r1.xyz, a_normal), dot(r2.xyz, a_normal));
    vec3 posed_n = dot(nn, nn) > 1e-18 ? safe_unit(nn) : a_normal;
#endif

    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 p = model * vec4(posed_p, 1.0);
    gl_Position = u_vp * p;
    v_world = p.xyz;
    v_normal = mat3(a_nx.xyz, a_ny.xyz, a_nz.xyz) * posed_n;
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
}
";

#[cfg(feature = "extras")]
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
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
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

#[cfg(feature = "extras")]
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
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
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
#[cfg(feature = "extras")]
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

#[cfg(feature = "extras")]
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
    vec4 u_joints[768];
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
    int j0 = int(a_joints.x) * 3;
    vec4 r0 = u_joints[j0], r1 = u_joints[j0 + 1], r2 = u_joints[j0 + 2];
    if (a_weights.y > 0.0) {
        int j1 = int(a_joints.y) * 3;
        r0 = r0 * a_weights.x + u_joints[j1] * a_weights.y;
        r1 = r1 * a_weights.x + u_joints[j1 + 1] * a_weights.y;
        r2 = r2 * a_weights.x + u_joints[j1 + 2] * a_weights.y;
        if (a_weights.z > 0.0) {
            int j2 = int(a_joints.z) * 3;
            r0 += u_joints[j2] * a_weights.z;
            r1 += u_joints[j2 + 1] * a_weights.z;
            r2 += u_joints[j2 + 2] * a_weights.z;
            if (a_weights.w > 0.0) {
                int j3 = int(a_joints.w) * 3;
                r0 += u_joints[j3] * a_weights.w;
                r1 += u_joints[j3 + 1] * a_weights.w;
                r2 += u_joints[j3 + 2] * a_weights.w;
            }
        }
    }
    vec3 posed = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    gl_Position = u_vp * (model * vec4(posed, 1.0));
    v_color = a_color.rgb;
}
";

#[cfg(feature = "extras")]
const FS_WIRE: &str = r"#version 300 es
precision highp float;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
};
in vec3 v_color;
out vec4 o_color;
void main() {
    vec3 col = sqrt(max(u_base.rgb * v_color, vec3(0.0))) + vec3(0.11, 0.085, 0.045);
    o_color = vec4(col, 1.0);
}
";

// Shadow pass shaders (remap [0, 1] u_light_vp clip Z to [-1, 1] WebGL NDC).
#[cfg(feature = "extras")]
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

#[cfg(feature = "extras")]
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
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
};
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
out vec3 v_world;
out vec2 v_uv;
out float v_alpha;
void main() {
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 wp = model * vec4(a_pos, 1.0);
    vec4 clip = u_light_vp * wp;
    clip.z = clip.z * 2.0 - clip.w;
    gl_Position = clip;
    v_world = wp.xyz;
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
    v_alpha = u_base.a * a_color.a;
}
";

#[cfg(feature = "extras")]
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
    vec4 u_joints[768];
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
    int j0 = int(a_joints.x) * 3;
    vec4 r0 = u_joints[j0], r1 = u_joints[j0 + 1], r2 = u_joints[j0 + 2];
    if (a_weights.y > 0.0) {
        int j1 = int(a_joints.y) * 3;
        r0 = r0 * a_weights.x + u_joints[j1] * a_weights.y;
        r1 = r1 * a_weights.x + u_joints[j1 + 1] * a_weights.y;
        r2 = r2 * a_weights.x + u_joints[j1 + 2] * a_weights.y;
        if (a_weights.z > 0.0) {
            int j2 = int(a_joints.z) * 3;
            r0 += u_joints[j2] * a_weights.z;
            r1 += u_joints[j2 + 1] * a_weights.z;
            r2 += u_joints[j2 + 2] * a_weights.z;
            if (a_weights.w > 0.0) {
                int j3 = int(a_joints.w) * 3;
                r0 += u_joints[j3] * a_weights.w;
                r1 += u_joints[j3 + 1] * a_weights.w;
                r2 += u_joints[j3 + 2] * a_weights.w;
            }
        }
    }
    vec3 posed = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 clip = u_light_vp * (model * vec4(posed, 1.0));
    clip.z = clip.z * 2.0 - clip.w;
    gl_Position = clip;
}
";

#[cfg(feature = "extras")]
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
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
};
layout(std140) uniform JointBlock {
    vec4 u_joints[768];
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
out vec3 v_world;
out vec2 v_uv;
out float v_alpha;
void main() {
    vec4 p4 = vec4(a_pos, 1.0);
    int j0 = int(a_joints.x) * 3;
    vec4 r0 = u_joints[j0], r1 = u_joints[j0 + 1], r2 = u_joints[j0 + 2];
    if (a_weights.y > 0.0) {
        int j1 = int(a_joints.y) * 3;
        r0 = r0 * a_weights.x + u_joints[j1] * a_weights.y;
        r1 = r1 * a_weights.x + u_joints[j1 + 1] * a_weights.y;
        r2 = r2 * a_weights.x + u_joints[j1 + 2] * a_weights.y;
        if (a_weights.z > 0.0) {
            int j2 = int(a_joints.z) * 3;
            r0 += u_joints[j2] * a_weights.z;
            r1 += u_joints[j2 + 1] * a_weights.z;
            r2 += u_joints[j2 + 2] * a_weights.z;
            if (a_weights.w > 0.0) {
                int j3 = int(a_joints.w) * 3;
                r0 += u_joints[j3] * a_weights.w;
                r1 += u_joints[j3 + 1] * a_weights.w;
                r2 += u_joints[j3 + 2] * a_weights.w;
            }
        }
    }
    vec3 posed = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 wp = model * vec4(posed, 1.0);
    vec4 clip = u_light_vp * wp;
    clip.z = clip.z * 2.0 - clip.w;
    gl_Position = clip;
    v_world = wp.xyz;
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
    v_alpha = u_base.a * a_color.a;
}
";

#[cfg(feature = "extras")]
const FS_SHADOW_OPAQUE: &str = r"#version 300 es
precision highp float;
void main() {}
";

#[cfg(feature = "extras")]
const FS_SHADOW_ALPHA: &str = r"#version 300 es
precision highp float;
layout(std140) uniform MaterialBlock {
    vec4 u_base;
    vec4 u_emission;
    vec4 u_options_m;
    vec4 u_flags;
    vec4 u_uv_rows[8];
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
};
layout(std140) uniform LightsBlock {
    vec4 _p[12];
    vec4 u_clip_planes[4];
    vec4 u_clip_shadow;
};
uniform sampler2D u_base_map;
in vec3 v_world;
in vec2 v_uv;
in float v_alpha;
void main() {
    if (u_clip_shadow.x > 0.5) {
        for (int i = 0; i < 4; i++) {
            if (float(i) < u_clip_shadow.x && dot(v_world, u_clip_planes[i].xyz) + u_clip_planes[i].w < 0.0) {
                discard;
            }
        }
    }
    if (u_options_m.z > 0.0 && texture(u_base_map, v_uv).a * v_alpha < u_options_m.z) { discard; }
}
";

// Dual-Kawase HDR bloom fullscreen vertex and fragment shaders (lazy-allocated only when bloom > 0).
#[cfg(feature = "extras")]
const VS_FULLSCREEN: &str = r"#version 300 es
precision highp float;
out vec2 v_uv;
void main() {
    // CW fullscreen triangle matching gl.front_face(GL::CW).
    vec2 p = vec2(float(gl_VertexID & 2), float((gl_VertexID << 1) & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    v_uv = p;
}
";

// Minimal fullscreen triangle vertex shader used by `BlitPostPass` when a raw shader
// does not declare custom `gl_VertexID` fullscreen vertex logic.
#[cfg(feature = "extras")]
pub(super) const VS_BLIT_POST: &str = r"#version 300 es
precision highp float;
out vec2 v_uv;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    v_uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
";

#[cfg(feature = "extras")]
const FS_BLOOM_EXTRACT: &str = r"#version 300 es
precision highp float;
layout(std140) uniform LightsBlock {
    vec4 u_light_meta;
    vec4 u_ambient_sky;
    vec4 u_ambient_gnd;
    vec4 u_fog_color;
    vec4 u_fog_params;
    vec4 u_sky_color;
    vec4 u_sun_dir;
    vec4 u_post_params;
    vec4 u_post_extra;
    vec4 u_ssao_dof;
    vec4 u_grade_dof;
    vec4 u_hdr_env_params;
    vec4 u_clip_planes[4];
    vec4 u_clip_shadow;
    vec4 u_point_shadow_pos;
    vec4 u_point_shadow_cfg;
    vec4 u_csm_splits;
    mat4 u_csm_vp[3];
    vec4 u_sh9[9];
};
uniform sampler2D u_scene;
uniform vec2 u_texel;
in vec2 v_uv;
out vec4 o_color;

vec3 extract_bright(vec3 c, float threshold) {
    vec3 clamped = max(c, vec3(0.0));
    float luma = max(clamped.r, max(clamped.g, clamped.b));
    float knee = max(threshold * 0.25, 0.05);
    float soft = clamp(luma - threshold + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / (4.0 * knee + 1e-5);
    float contrib = max(luma - threshold, soft) / max(luma, 1e-5);
    return min(clamped * max(contrib, 0.0), vec3(16.0));
}

void main() {
    float thresh = u_post_extra.y > 0.5 ? u_post_params.y : min(u_post_params.y, 0.85);
    vec2 d = u_texel * max(u_post_params.z, 0.5);
    vec3 s0 = extract_bright(texture(u_scene, v_uv).rgb, thresh);
    vec3 s1 = extract_bright(texture(u_scene, v_uv + vec2(-d.x, -d.y)).rgb, thresh);
    vec3 s2 = extract_bright(texture(u_scene, v_uv + vec2( d.x, -d.y)).rgb, thresh);
    vec3 s3 = extract_bright(texture(u_scene, v_uv + vec2(-d.x,  d.y)).rgb, thresh);
    vec3 s4 = extract_bright(texture(u_scene, v_uv + vec2( d.x,  d.y)).rgb, thresh);
    o_color = vec4(s0 * 0.5 + (s1 + s2 + s3 + s4) * 0.125, 1.0);
}
";

#[cfg(feature = "extras")]
const FS_BLOOM_DOWN: &str = r"#version 300 es
precision highp float;
layout(std140) uniform LightsBlock {
    vec4 u_light_meta;
    vec4 u_ambient_sky;
    vec4 u_ambient_gnd;
    vec4 u_fog_color;
    vec4 u_fog_params;
    vec4 u_sky_color;
    vec4 u_sun_dir;
    vec4 u_post_params;
    vec4 u_post_extra;
    vec4 u_ssao_dof;
    vec4 u_grade_dof;
    vec4 u_hdr_env_params;
    vec4 u_clip_planes[4];
    vec4 u_clip_shadow;
    vec4 u_point_shadow_pos;
    vec4 u_point_shadow_cfg;
    vec4 u_csm_splits;
    mat4 u_csm_vp[3];
    vec4 u_sh9[9];
};
uniform sampler2D u_bloom;
uniform vec2 u_texel;
in vec2 v_uv;
out vec4 o_color;
void main() {
    vec2 d = u_texel * max(u_post_params.z, 0.5);
    vec3 sum = texture(u_bloom, v_uv).rgb * 4.0;
    sum += texture(u_bloom, v_uv + vec2(-d.x, -d.y)).rgb;
    sum += texture(u_bloom, v_uv + vec2( d.x, -d.y)).rgb;
    sum += texture(u_bloom, v_uv + vec2(-d.x,  d.y)).rgb;
    sum += texture(u_bloom, v_uv + vec2( d.x,  d.y)).rgb;
    o_color = vec4(sum * 0.125, 1.0);
}
";

#[cfg(feature = "extras")]
const FS_BLOOM_UP: &str = r"#version 300 es
precision highp float;
layout(std140) uniform LightsBlock {
    vec4 u_light_meta;
    vec4 u_ambient_sky;
    vec4 u_ambient_gnd;
    vec4 u_fog_color;
    vec4 u_fog_params;
    vec4 u_sky_color;
    vec4 u_sun_dir;
    vec4 u_post_params;
    vec4 u_post_extra;
    vec4 u_ssao_dof;
    vec4 u_grade_dof;
    vec4 u_hdr_env_params;
    vec4 u_clip_planes[4];
    vec4 u_clip_shadow;
    vec4 u_point_shadow_pos;
    vec4 u_point_shadow_cfg;
    vec4 u_csm_splits;
    mat4 u_csm_vp[3];
    vec4 u_sh9[9];
};
uniform sampler2D u_bloom;
uniform vec2 u_texel;
in vec2 v_uv;
out vec4 o_color;
void main() {
    vec2 d = u_texel * max(u_post_params.z, 0.5);
    vec3 sum = texture(u_bloom, v_uv + vec2(-d.x * 2.0, 0.0)).rgb;
    sum += texture(u_bloom, v_uv + vec2(-d.x,  d.y)).rgb * 2.0;
    sum += texture(u_bloom, v_uv + vec2(0.0,  d.y * 2.0)).rgb;
    sum += texture(u_bloom, v_uv + vec2( d.x,  d.y)).rgb * 2.0;
    sum += texture(u_bloom, v_uv + vec2( d.x * 2.0, 0.0)).rgb;
    sum += texture(u_bloom, v_uv + vec2( d.x, -d.y)).rgb * 2.0;
    sum += texture(u_bloom, v_uv + vec2(0.0, -d.y * 2.0)).rgb;
    sum += texture(u_bloom, v_uv + vec2(-d.x, -d.y)).rgb * 2.0;
    o_color = vec4(sum / 12.0, 1.0);
}
";

// Extended FinishPro pass: procedural sky dome, Dual-Kawase HDR bloom composite,
// ACES/AgX/Khronos PBR Neutral/Reinhard tonemappers, exposure, CA, and vignette.
#[cfg(feature = "extras")]
const VS_FINISH_PRO: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
uniform mat4 u_inv_vp;
out vec2 v_uv;
out vec2 v_scene_uv;
out vec2 v_p;
out vec4 v_near;
out vec4 v_far;
flat out float v_height;
flat out vec3 v_halo_tint;
void main() {
    vec2 p = vec2(float(gl_VertexID & 2), float((gl_VertexID << 1) & 2));
    vec2 ndc = p * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
    v_uv = p;
    v_scene_uv = vec2(p.x, 1.0 - p.y);
    v_p = (v_scene_uv - 0.5) * vec2(u_options.w, 1.0);
    v_near = u_inv_vp * vec4(ndc, 0.0, 1.0);
    v_far = u_inv_vp * vec4(ndc, 1.0, 1.0);
    v_height = floor(1.0 / u_options.y + 0.5);
    vec3 tint = vec3(0.092, 0.097, 0.123);
    if (u_eye.w == 1.0) { tint += vec3(0.135, 0.031, 0.004); }
    if (u_eye.w == 2.0) { tint += vec3(0.01, 0.05, 0.115); }
    v_halo_tint = tint;
}
";

#[cfg(feature = "extras")]
const FS_FINISH_PRO: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(std140) uniform LightsBlock {
    vec4 u_light_meta;
    vec4 u_ambient_sky;
    vec4 u_ambient_gnd;
    vec4 u_fog_color;
    vec4 u_fog_params;
    vec4 u_sky_color;
    vec4 u_sun_dir;
    vec4 u_post_params;
    vec4 u_post_extra;
    vec4 u_ssao_dof;
    vec4 u_grade_dof;
    vec4 u_hdr_env_params;
    vec4 u_clip_planes[4];
    vec4 u_clip_shadow;
    vec4 u_point_shadow_pos;
    vec4 u_point_shadow_cfg;
    vec4 u_csm_splits;
    mat4 u_csm_vp[3];
    vec4 u_sh9[9];
};
uniform mat4 u_inv_vp;
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform highp sampler2D u_depth;
uniform sampler2D u_env_map;
#ifdef KOMYO_KSL_POST
uniform float u_time;
#endif
in vec2 v_uv;
in vec2 v_scene_uv;
in vec2 v_p;
in vec4 v_near;
in vec4 v_far;
flat in float v_height;
flat in vec3 v_halo_tint;
out vec4 o_color;

vec3 safe_unit(vec3 v) { return v * inversesqrt(max(1e-22, dot(v, v))); }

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

float fast_halo(float r2) {
    float t = 1.0 / (1.0 + r2 * (1.378952 + r2 * (0.8856908 + r2 * 0.6364759)));
    t *= t;
    return t * t;
}

float hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

vec3 eval_stars(vec3 d) {
    if (d.y < 0.0) { return vec3(0.0); }
    vec3 p1 = floor(d * 190.0);
    vec3 f1 = fract(d * 190.0) - 0.5;
    float h1 = hash31(p1);
    float s1 = smoothstep(0.985, 0.9995, h1) * smoothstep(0.45, 0.08, length(f1));
    vec3 p2 = floor(d * 340.0);
    vec3 f2 = fract(d * 340.0) - 0.5;
    float h2 = hash31(p2 + 17.0);
    float s2 = smoothstep(0.990, 0.9995, h2) * smoothstep(0.42, 0.06, length(f2)) * 0.65;
    vec3 tint = mix(vec3(0.75, 0.85, 1.0), vec3(1.0, 0.92, 0.78), fract(h1 * 37.1));
    float horizon_fade = smoothstep(0.02, 0.22, d.y);
    return tint * (s1 + s2) * 3.5 * horizon_fade;
}

vec3 sample_hdr_env_sky(vec3 d) {
    vec3 unit = safe_unit(d);
    float u = atan(unit.z, unit.x) / 6.28318530718 + 0.5 + u_hdr_env_params.z / 6.28318530718;
    float v = acos(clamp(unit.y, -1.0, 1.0)) / 3.14159265359;
    if (u_csm_splits.w > 0.5) {
        float mips = max(u_hdr_env_params.w, 1.0);
        int tex_h = textureSize(u_env_map, 0).y;
        float band_h = max(float(tex_h) / mips, 1.0);
        float half_v = 0.5 / band_h;
        v = clamp(v, half_v, 1.0 - half_v) / mips;
    }
    vec4 s = textureLod(u_env_map, vec2(u, v), 0.0);
    vec3 rgb = u_hdr_env_params.x > 1.5 ? (s.rgb * (s.a * 16.0)) : s.rgb;
    return rgb * u_hdr_env_params.y;
}

vec3 eval_sky(vec3 dir) {
    int mode = int(u_fog_params.w + 0.5);
    if (mode == 4) {
        return u_sky_color.rgb;
    }
    if (u_hdr_env_params.x > 0.5) {
        return sample_hdr_env_sky(dir);
    }
    if (mode == 0) {
        float halo = fast_halo(dot(v_p, v_p));
        vec2 top_coord = vec2(gl_FragCoord.x, v_height - gl_FragCoord.y);
        float noise = fract(52.982 * fract(dot(top_coord, vec2(0.06711056, 0.00583715)))) - 0.5;
        vec3 backdrop = vec3(0.044, 0.046, 0.06) + v_halo_tint * halo + noise / 255.0;
        return fast_pow_22(backdrop);
    }
    if (mode == 1) {
        vec3 sun = safe_unit(u_sun_dir.xyz);
        float y = clamp(dir.y, 0.0, 1.0);
        float horizon = exp(-y * 4.2);
        vec3 zenith = vec3(0.09, 0.28, 0.78);
        vec3 hor_col = vec3(0.58, 0.74, 0.94);
        vec3 sky = mix(zenith, hor_col, horizon);
        float mu = dot(dir, sun);
        float rayleigh = 0.75 + 0.25 * mu * mu;
        float mie = 0.04 / pow(max(1.5776 - 1.52 * mu, 0.02), 1.5);
        float sun_disc = smoothstep(0.9985, 0.9996, mu);
        sky = sky * rayleigh + vec3(1.0, 0.88, 0.68) * (mie * 0.16) + vec3(10.0, 8.8, 6.8) * sun_disc;
        vec3 gnd = mix(hor_col * 0.65, vec3(0.10, 0.11, 0.12), smoothstep(0.0, -0.35, dir.y));
        return dir.y >= 0.0 ? sky : mix(sky, gnd, smoothstep(0.0, -0.06, dir.y));
    }
    if (mode == 2) {
        vec3 sun = safe_unit(vec3(u_sun_dir.x, clamp(u_sun_dir.y, 0.05, 0.26), u_sun_dir.z));
        float y = clamp(dir.y, 0.0, 1.0);
        vec3 zenith = vec3(0.06, 0.08, 0.26);
        vec3 mid = vec3(0.55, 0.18, 0.28);
        vec3 hor_col = vec3(1.45, 0.45, 0.14);
        vec3 sky = mix(mix(hor_col, mid, smoothstep(0.0, 0.28, y)), zenith, smoothstep(0.18, 0.85, y));
        float mu = dot(dir, sun);
        float glow = 0.05 / pow(max(1.49 - 1.40 * mu, 0.025), 1.5);
        float sun_disc = smoothstep(0.9965, 0.9992, mu);
        sky += vec3(1.5, 0.58, 0.18) * (glow * 0.22) + vec3(12.0, 6.2, 2.2) * sun_disc;
        vec3 gnd = mix(vec3(0.24, 0.10, 0.07), vec3(0.03, 0.02, 0.03), smoothstep(0.0, -0.3, dir.y));
        return dir.y >= 0.0 ? sky : mix(sky, gnd, smoothstep(0.0, -0.05, dir.y));
    }
    float y = clamp(dir.y, 0.0, 1.0);
    vec3 sky = mix(vec3(0.024, 0.038, 0.082), vec3(0.005, 0.010, 0.032), smoothstep(0.0, 0.65, y));
    vec3 moon_dir = safe_unit(u_sun_dir.xyz);
    float moon_mu = max(dot(dir, moon_dir), 0.0);
    float m2 = moon_mu * moon_mu;
    float m4 = m2 * m2;
    float m8 = m4 * m4;
    sky += vec3(0.12, 0.18, 0.34) * (m8 * m8 * 0.35) + vec3(1.8, 2.1, 2.6) * smoothstep(0.9988, 0.9995, moon_mu);
    sky += eval_stars(dir);
    vec3 gnd = mix(vec3(0.018, 0.024, 0.042), vec3(0.004, 0.005, 0.010), smoothstep(0.0, -0.3, dir.y));
    return dir.y >= 0.0 ? sky : mix(sky, gnd, smoothstep(0.0, -0.05, dir.y));
}

vec3 tonemap_aces(vec3 x) {
    vec3 c = max(x, vec3(0.0));
    return clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), vec3(0.0), vec3(1.0));
}

vec3 agx_contrast(vec3 x) {
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    return 15.5 * x4 * x2
         - 40.14 * x4 * x
         + 31.96 * x4
         - 6.868 * x2 * x
         + 0.4298 * x2
         + 0.1191 * x
         - 0.00232;
}

vec3 tonemap_agx(vec3 val) {
    const mat3 agx_mat = mat3(
        0.842479062253094, 0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772, 0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104
    );
    const mat3 agx_mat_inv = mat3(
        1.19687900512017, -0.0528968517574562, -0.0529716355144438,
        -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
        -0.0990297440797205, -0.0989611768448433, 1.15107367264116
    );
    const float min_ev = -12.47393;
    const float max_ev = 4.026069;
    vec3 c = max(val, vec3(0.0));
    c = agx_mat * c;
    c = clamp(log2(max(c, vec3(1e-10))), min_ev, max_ev);
    c = (c - min_ev) / (max_ev - min_ev);
    c = agx_contrast(c);
    c = agx_mat_inv * c;
    return fast_pow_22(c);
}

vec3 tonemap_neutral(vec3 color) {
    const float start_compression = 0.76;
    const float desaturation = 0.15;
    vec3 c = max(color, vec3(0.0));
    float x = min(c.r, min(c.g, c.b));
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    c -= offset;
    float peak = max(c.r, max(c.g, c.b));
    if (peak < start_compression) { return clamp(c, vec3(0.0), vec3(1.0)); }
    float d = 1.0 - start_compression;
    float new_peak = 1.0 - d * d / (peak + d - start_compression);
    c *= new_peak / peak;
    float g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return clamp(mix(c, vec3(new_peak), g), vec3(0.0), vec3(1.0));
}

vec3 tonemap_reinhard(vec3 x) {
    vec3 c = max(x, vec3(0.0));
    return c / (1.0 + c);
}

float ign_noise(vec2 px) {
    return fract(52.9829189 * fract(dot(px, vec2(0.06711056, 0.00583715))));
}

vec3 reconstruct_world(vec2 suv, float d) {
    vec4 clip = vec4(suv.x * 2.0 - 1.0, 1.0 - suv.y * 2.0, d, 1.0);
    vec4 w = u_inv_vp * clip;
    float inv_w = abs(w.w) > 1e-6 ? (1.0 / w.w) : 1.0;
    return w.xyz * inv_w;
}

float linearize_depth(vec2 suv, float d) {
    if (d >= 0.9999) {
        return 1e5;
    }
    if (abs(u_inv_vp[2].w) > 1e-7) {
        vec4 clip = vec4(suv.x * 2.0 - 1.0, 1.0 - suv.y * 2.0, d, 1.0);
        float w = u_inv_vp[0].w * clip.x + u_inv_vp[1].w * clip.y
                + u_inv_vp[2].w * clip.z + u_inv_vp[3].w;
        return 1.0 / max(abs(w), 1e-6);
    }
    return length(reconstruct_world(suv, d) - u_eye.xyz);
}

vec3 reconstruct_normal(ivec2 src_xy, ivec2 max_xy, vec2 suv, float center_d, vec3 p, vec3 view_dir) {
    vec2 texel = u_options.xy;
    ivec2 xy_l = clamp(src_xy + ivec2(-1, 0), ivec2(0), max_xy);
    ivec2 xy_r = clamp(src_xy + ivec2( 1, 0), ivec2(0), max_xy);
    ivec2 xy_u = clamp(src_xy + ivec2( 0,-1), ivec2(0), max_xy);
    ivec2 xy_d = clamp(src_xy + ivec2( 0, 1), ivec2(0), max_xy);
    float dl = texelFetch(u_depth, xy_l, 0).r;
    float dr = texelFetch(u_depth, xy_r, 0).r;
    float du = texelFetch(u_depth, xy_u, 0).r;
    float dd = texelFetch(u_depth, xy_d, 0).r;

    bool use_r = src_xy.x == 0
        ? true
        : (src_xy.x == max_xy.x ? false : (abs(dr - center_d) < abs(dl - center_d)));
    bool use_d = src_xy.y == 0
        ? true
        : (src_xy.y == max_xy.y ? false : (abs(dd - center_d) < abs(du - center_d)));
    float dx_d = use_r ? dr : dl;
    float dy_d = use_d ? dd : du;
    vec3 n = view_dir;
    if (dx_d < 0.9999 && dy_d < 0.9999) {
        vec2 uv_x = suv + vec2(use_r ? texel.x : -texel.x, 0.0);
        vec2 uv_y = suv + vec2(0.0, use_d ? texel.y : -texel.y);
        vec3 px = reconstruct_world(uv_x, dx_d);
        vec3 py = reconstruct_world(uv_y, dy_d);
        vec3 dpdx = use_r ? (px - p) : (p - px);
        vec3 dpdy = use_d ? (py - p) : (p - py);
        vec3 cand = cross(dpdx, dpdy);
        if (dot(cand, cand) > 1e-18) {
            n = safe_unit(cand);
            if (dot(n, view_dir) < 0.0) {
                n = -n;
            }
        }
    }
    return n;
}

float compute_ssao(ivec2 src_xy, ivec2 max_xy, vec2 suv, float center_d) {
    if (center_d >= 0.9999) {
        return 1.0;
    }
    vec2 texel = u_options.xy;
    vec3 p = reconstruct_world(suv, center_d);
    vec3 view_dir = safe_unit(u_eye.xyz - p);
    vec3 n = reconstruct_normal(src_xy, max_xy, suv, center_d, p, view_dir);

    float radius = u_ssao_dof.y;
    vec3 p_step_y = reconstruct_world(suv + vec2(0.0, texel.y), center_d);
    float px_world = max(length(p_step_y - p), 1e-4);
    float px_radius = clamp(radius / px_world, 5.0, 48.0);
    vec2 uv_radius = px_radius * texel;

    float base_ang = ign_noise(gl_FragCoord.xy) * 6.2831853;
    float occ = 0.0;
    float max_dist = max(radius * 2.0, 0.08);
    for (int i = 0; i < 12; i++) {
        float rad = sqrt((float(i) + 0.5) / 12.0);
        float ang = float(i) * 2.39996323 + base_ang;
        vec2 tap_uv = clamp(
            suv + vec2(cos(ang), sin(ang)) * (rad * uv_radius),
            texel * 0.5,
            vec2(1.0) - texel * 0.5
        );
        float tap_d = texture(u_depth, tap_uv).r;
        if (tap_d >= 0.9999) {
            continue;
        }
        vec3 diff = reconstruct_world(tap_uv, tap_d) - p;
        float dist2 = dot(diff, diff);
        if (dist2 < 1e-8) {
            continue;
        }
        float dist = sqrt(dist2);
        float nd = dot(n, diff / dist) - 0.04;
        float range_att = clamp(1.0 - dist / max_dist, 0.0, 1.0);
        occ += max(nd, 0.0) * range_att * range_att;
    }
    float raw_ao = clamp(1.0 - occ * (3.4 / 12.0), 0.1, 1.0);
    return clamp(1.0 - (1.0 - raw_ao) * u_ssao_dof.x, 0.05, 1.0);
}

float compute_coc(float linear_z) {
    float dof_focus = u_ssao_dof.z;
    float dof_aperture = u_ssao_dof.w;
    float dof_max_blur = u_grade_dof.x;
    return clamp(
        abs(linear_z - dof_focus) / max(linear_z, 0.05) * dof_aperture * dof_max_blur * 4.0,
        0.0,
        dof_max_blur * 3.0
    );
}

vec3 apply_dof(vec2 suv, vec3 center_lin, vec3 sky_lin, float center_z, float center_coc) {
    if (center_coc <= 0.12) {
        return center_lin;
    }
    vec2 texel = u_options.xy;
    float base_ang = ign_noise(gl_FragCoord.xy + vec2(13.7, 29.3)) * 6.2831853;
    vec3 acc = center_lin;
    float w_sum = 1.0;
    for (int i = 0; i < 12; i++) {
        float rad = sqrt((float(i) + 0.5) / 12.0);
        float ang = float(i) * 2.39996323 + base_ang;
        vec2 tap_uv = clamp(
            suv + vec2(cos(ang), sin(ang)) * (rad * center_coc) * texel,
            texel * 0.5,
            vec2(1.0) - texel * 0.5
        );
        float tap_d = texture(u_depth, tap_uv).r;
        float tap_z = linearize_depth(tap_uv, tap_d);
        float tap_coc = compute_coc(tap_z);
        float w = (tap_z < center_z - 0.15) ? smoothstep(0.1, 1.5, tap_coc) : 1.0;
        vec4 tap = texture(u_scene, tap_uv);
        vec3 tap_lin = sky_lin * (1.0 - tap.a) + tap.rgb;
        acc += tap_lin * w;
        w_sum += w;
    }
    return acc / w_sum;
}

vec3 grade_and_tonemap(vec3 lin, float v_att) {
    lin *= u_sky_color.w;
    float temperature = u_grade_dof.w;
    if (abs(temperature) > 1e-4) {
        vec3 wb = vec3(
            1.0 + temperature * 0.25,
            1.0 + temperature * 0.04,
            1.0 - temperature * 0.25
        );
        lin = max(lin * wb, vec3(0.0));
    }
    int tm = int(u_sun_dir.w + 0.5);
    if (tm == 4) {
        return fast_iec_srgb(clamp(lin * v_att, vec3(0.0), vec3(1.0)));
    }
    vec3 mapped;
    if (tm == 1) {
        mapped = tonemap_agx(lin);
    } else if (tm == 2) {
        mapped = tonemap_neutral(lin);
    } else if (tm == 3) {
        mapped = tonemap_reinhard(lin);
    } else {
        mapped = tonemap_aces(lin);
    }
    float contrast = u_grade_dof.z;
    if (abs(contrast - 1.0) > 1e-4) {
        mapped = clamp((mapped - vec3(0.18)) * contrast + vec3(0.18), vec3(0.0), vec3(1.0));
    }
    float saturation = u_grade_dof.y;
    if (abs(saturation - 1.0) > 1e-4) {
        float luma = dot(mapped, vec3(0.2126, 0.7152, 0.0722));
        mapped = clamp(mix(vec3(luma), mapped, saturation), vec3(0.0), vec3(1.0));
    }
    mapped *= v_att;
    return fast_iec_srgb(mapped);
}

vec3 sample_fxaa_srgb(vec2 uv, vec3 sky_lin, float v_att, float ao_factor) {
    vec2 c_uv = clamp(uv, u_options.xy * 0.5, vec2(1.0) - u_options.xy * 0.5);
    vec4 data = texture(u_scene, c_uv);
    vec3 lin = sky_lin * (1.0 - data.a) + data.rgb * ao_factor;
    if (u_post_params.x > 0.0) {
        lin += texture(u_bloom, c_uv).rgb * (u_post_params.x * 0.45);
    }
    return grade_and_tonemap(lin, v_att);
}

vec3 apply_fxaa(vec3 rgb_m, vec2 suv, vec3 sky_lin, float v_att, float ao_factor) {
    vec2 texel = u_options.xy;
    vec3 luma_w = vec3(0.299, 0.587, 0.114);
    float luma_m = dot(rgb_m, luma_w);
    float luma_nw = dot(sample_fxaa_srgb(suv + vec2(-texel.x, -texel.y), sky_lin, v_att, ao_factor), luma_w);
    float luma_ne = dot(sample_fxaa_srgb(suv + vec2( texel.x, -texel.y), sky_lin, v_att, ao_factor), luma_w);
    float luma_sw = dot(sample_fxaa_srgb(suv + vec2(-texel.x,  texel.y), sky_lin, v_att, ao_factor), luma_w);
    float luma_se = dot(sample_fxaa_srgb(suv + vec2( texel.x,  texel.y), sky_lin, v_att, ao_factor), luma_w);

    float luma_min = min(luma_m, min(min(luma_nw, luma_ne), min(luma_sw, luma_se)));
    float luma_max = max(luma_m, max(max(luma_nw, luma_ne), max(luma_sw, luma_se)));
    float luma_range = luma_max - luma_min;
    if (luma_range < max(0.0312, luma_max * 0.125)) {
        return rgb_m;
    }

    vec2 dir;
    dir.x = -((luma_nw + luma_ne) - (luma_sw + luma_se));
    dir.y =  ((luma_nw + luma_sw) - (luma_ne + luma_se));
    float dir_reduce = max((luma_nw + luma_ne + luma_sw + luma_se) * 0.03125, 0.0078125);
    float rcp_dir_min = 1.0 / (min(abs(dir.x), abs(dir.y)) + dir_reduce);
    dir = clamp(dir * rcp_dir_min, vec2(-8.0), vec2(8.0)) * texel;

    vec3 rgb_a = 0.5 * (
        sample_fxaa_srgb(suv + dir * (1.0 / 3.0 - 0.5), sky_lin, v_att, ao_factor) +
        sample_fxaa_srgb(suv + dir * (2.0 / 3.0 - 0.5), sky_lin, v_att, ao_factor)
    );
    vec3 rgb_b = rgb_a * 0.5 + 0.25 * (
        sample_fxaa_srgb(suv + dir * -0.5, sky_lin, v_att, ao_factor) +
        sample_fxaa_srgb(suv + dir *  0.5, sky_lin, v_att, ao_factor)
    );
    float luma_b = dot(rgb_b, luma_w);
    return (luma_b < luma_min || luma_b > luma_max) ? rgb_a : rgb_b;
}

vec3 compute_ssr(ivec2 src_xy, ivec2 max_xy, vec2 suv, float center_d) {
    if (center_d >= 0.9999) {
        return vec3(0.0);
    }
    vec3 p = reconstruct_world(suv, center_d);
    vec3 to_eye = u_eye.xyz - p;
    float cam_dist = length(to_eye);
    vec3 view_dir = to_eye / max(cam_dist, 1e-5);
    vec3 n = reconstruct_normal(src_xy, max_xy, suv, center_d, p, view_dir);
    vec3 refl_dir = reflect(-view_dir, n);
    if (dot(refl_dir, n) <= 0.01) {
        return vec3(0.0);
    }

    int max_steps = clamp(int(u_point_shadow_cfg.z + 0.5), 4, 64);
    float step0 = clamp(cam_dist * 0.035, 0.06, 0.22);
    float jitter = 0.45 + 0.5 * ign_noise(gl_FragCoord.xy + vec2(3.1, 7.7));
    vec3 origin = p + n * max(cam_dist * 0.004, 0.015);
    float t_prev = 0.0;
    bool hit = false;
    vec2 hit_uv = vec2(0.0);

    for (int i = 0; i < 64; i++) {
        if (i >= max_steps) { break; }
        float fi = float(i) + jitter;
        float t_curr = step0 * (fi + 0.04 * fi * fi);
        vec3 sp = origin + refl_dir * t_curr;
        vec4 clip = u_vp * vec4(sp, 1.0);
        if (clip.w <= 1e-4) { break; }
        vec3 ndc = clip.xyz / clip.w;
        vec2 uv = ndc.xy * 0.5 + 0.5;
        if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998) { break; }
        float ray_d = ndc.z * 0.5 + 0.5;
        if (ray_d <= 0.0 || ray_d >= 1.0) { break; }
        float scene_d = texture(u_depth, uv).r;
        if (scene_d < 0.9999 && ray_d > scene_d) {
            float ray_z = linearize_depth(uv, ray_d);
            float scene_z = linearize_depth(uv, scene_d);
            float step_delta = max(t_curr - t_prev, step0);
            float thickness = max(0.55, step_delta * 2.5);
            if (ray_z > scene_z && (ray_z - scene_z) < thickness) {
                float lo = t_prev;
                float hi = t_curr;
                for (int b = 0; b < 4; b++) {
                    float mid = 0.5 * (lo + hi);
                    vec3 mp = origin + refl_dir * mid;
                    vec4 mc = u_vp * vec4(mp, 1.0);
                    if (mc.w > 1e-4) {
                        vec3 mndc = mc.xyz / mc.w;
                        vec2 muv = clamp(mndc.xy * 0.5 + 0.5, vec2(0.001), vec2(0.999));
                        float mrd = mndc.z * 0.5 + 0.5;
                        float msd = texture(u_depth, muv).r;
                        if (msd < 0.9999 && mrd > msd) {
                            hi = mid;
                            uv = muv;
                        } else {
                            lo = mid;
                        }
                    }
                }
                hit = true;
                hit_uv = uv;
                break;
            }
        }
        t_prev = t_curr;
    }

    if (!hit) {
        return vec3(0.0);
    }
    vec4 refl_sample = texture(u_scene, hit_uv);
    vec2 edge = min(hit_uv, vec2(1.0) - hit_uv);
    float edge_fade = smoothstep(0.0, 0.08, min(edge.x, edge.y));
    float nv = clamp(dot(n, view_dir), 0.0, 1.0);
    float fresnel = 0.25 + 0.75 * pow(1.0 - nv, 3.0);
    return refl_sample.rgb * (refl_sample.a * u_point_shadow_cfg.y * fresnel * edge_fade);
}

#ifdef KOMYO_KSL_POST
// __KSL_POST_FN__
#endif

void main() {
    vec3 ray_dir = safe_unit(v_far.xyz / v_far.w - v_near.xyz / v_near.w);
    vec3 sky_lin = eval_sky(ray_dir);
    ivec2 max_xy = textureSize(u_scene, 0) - ivec2(1);
    ivec2 src_xy = clamp(
        ivec2(int(gl_FragCoord.x), int(v_height) - 1 - int(gl_FragCoord.y)),
        ivec2(0),
        max_xy
    );
#ifdef KOMYO_KSL_POST
    bool need_depth = true;
#else
    bool need_depth = u_ssao_dof.x > 0.0 || u_ssao_dof.w > 0.0 || u_point_shadow_cfg.y > 0.0;
#endif
    float center_d = need_depth ? texelFetch(u_depth, src_xy, 0).r : 1.0;
    float ao_factor = u_ssao_dof.x > 0.0
        ? compute_ssao(src_xy, max_xy, v_scene_uv, center_d)
        : 1.0;

    vec3 lin;
    if (u_post_extra.x > 0.0) {
        vec2 ca_off = (v_scene_uv - 0.5) * (u_post_extra.x * 0.02);
        vec4 dr = texture(u_scene, clamp(v_scene_uv + ca_off, vec2(0.0), vec2(1.0)));
        vec4 dg = texture(u_scene, v_scene_uv);
        vec4 db = texture(u_scene, clamp(v_scene_uv - ca_off, vec2(0.0), vec2(1.0)));
        lin = vec3(
            sky_lin.r * (1.0 - dr.a) + dr.r * ao_factor,
            sky_lin.g * (1.0 - dg.a) + dg.g * ao_factor,
            sky_lin.b * (1.0 - db.a) + db.b * ao_factor
        );
    } else {
        vec4 data = texelFetch(u_scene, src_xy, 0);
        lin = sky_lin * (1.0 - data.a) + data.rgb * ao_factor;
    }

    if (u_point_shadow_cfg.y > 0.0) {
        lin += compute_ssr(src_xy, max_xy, v_scene_uv, center_d);
    }

    float center_coc = 0.0;
    if (u_ssao_dof.w > 0.0) {
        float center_z = linearize_depth(v_scene_uv, center_d);
        center_coc = compute_coc(center_z);
        lin = apply_dof(v_scene_uv, lin, sky_lin, center_z, center_coc);
    }
    if (u_post_params.x > 0.0) {
        vec3 bloom = texture(u_bloom, v_scene_uv).rgb;
        lin += bloom * (u_post_params.x * 0.45);
    }

    float v_att = 1.0;
    if (u_post_params.w > 0.0) {
        vec2 vq = v_uv * 2.0 - 1.0;
        v_att = clamp(1.0 - dot(vq, vq) * (0.45 * u_post_params.w), 0.0, 1.0);
    }

    vec3 srgb = grade_and_tonemap(lin, v_att);
    if (u_post_extra.w > 0.5 && center_coc <= 0.5) {
        srgb = apply_fxaa(srgb, v_scene_uv, sky_lin, v_att, ao_factor);
    }
#ifdef KOMYO_KSL_POST
    srgb = clamp(ksl_eval_post(srgb, v_scene_uv, center_d, u_time, vec4(0.0), vec4(0.0)), vec3(0.0), vec3(1.0));
#endif
    o_color = vec4(srgb, 1.0);
}
";

// GPU instanced 32-byte camera-facing soft-disc billboard particle shaders.
#[cfg(feature = "extras")]
const VS_PARTICLE_BILLBOARD: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
uniform vec3 u_cam_right;
uniform vec3 u_cam_up;
layout(location = 0) in vec2 a_corner;
layout(location = 1) in vec4 a_pos_size;
layout(location = 2) in vec4 a_color;
out vec2 v_quad_uv;
out vec4 v_color;
void main() {
    float size = max(a_pos_size.w, 0.0);
    vec3 world = a_pos_size.xyz
        + u_cam_right * (a_corner.x * size)
        + u_cam_up * (a_corner.y * size);
    gl_Position = u_vp * vec4(world, 1.0);
    v_quad_uv = a_corner;
    v_color = a_color;
}
";

#[cfg(feature = "extras")]
const FS_PARTICLE_BILLBOARD: &str = r"#version 300 es
precision highp float;
in vec2 v_quad_uv;
in vec4 v_color;
out vec4 o_color;
void main() {
    float mask = 1.0 - smoothstep(0.08, 0.5, length(v_quad_uv));
    float alpha = v_color.a * mask;
    if (alpha < 0.01) { discard; }
    o_color = vec4(v_color.rgb, alpha);
}
";

// Native GPU line-list shaders (28-byte LineVertex: vec3 pos + vec4 color).
#[cfg(feature = "extras")]
const VS_LINE: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec4 a_color;
out vec4 v_color;
out vec3 v_world;
void main() {
    gl_Position = u_vp * vec4(a_pos, 1.0);
    v_color = a_color;
    v_world = a_pos;
}
";

#[cfg(feature = "extras")]
const FS_LINE: &str = r"#version 300 es
precision highp float;
layout(std140) uniform LightsBlock {
    vec4 _p[12];
    vec4 u_clip_planes[4];
    vec4 u_clip_shadow;
};
in vec4 v_color;
in vec3 v_world;
out vec4 o_color;
void main() {
    int cn = int(u_clip_shadow.x + 0.5);
    for (int ci = 0; ci < 4; ci++) {
        if (ci < cn && dot(vec4(v_world, 1.0), u_clip_planes[ci]) < 0.0) { discard; }
    }
    if (v_color.a < 0.004) { discard; }
    o_color = v_color;
}
";

// Native GPU instanced textured billboard sprite shaders (48-byte SpriteInstance).
#[cfg(feature = "extras")]
const VS_SPRITE: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
uniform vec3 u_cam_right;
uniform vec3 u_cam_up;
layout(location = 0) in vec2 a_corner;
layout(location = 1) in vec4 a_pos_size;
layout(location = 2) in vec4 a_color;
layout(location = 3) in vec4 a_uv_rect;
out vec2 v_uv;
out vec4 v_color;
out vec3 v_world;
void main() {
    float size = max(a_pos_size.w, 0.0);
    vec3 world = a_pos_size.xyz
        + u_cam_right * (a_corner.x * size)
        + u_cam_up * (a_corner.y * size);
    gl_Position = u_vp * vec4(world, 1.0);
    vec2 q = vec2(a_corner.x + 0.5, 0.5 - a_corner.y);
    v_uv = mix(a_uv_rect.xy, a_uv_rect.zw, q);
    v_color = a_color;
    v_world = world;
}
";

#[cfg(feature = "extras")]
const FS_SPRITE: &str = r"#version 300 es
precision highp float;
layout(std140) uniform LightsBlock {
    vec4 _p[12];
    vec4 u_clip_planes[4];
    vec4 u_clip_shadow;
};
uniform sampler2D u_base_map;
in vec2 v_uv;
in vec4 v_color;
in vec3 v_world;
out vec4 o_color;
void main() {
    int cn = int(u_clip_shadow.x + 0.5);
    for (int ci = 0; ci < 4; ci++) {
        if (ci < cn && dot(vec4(v_world, 1.0), u_clip_planes[ci]) < 0.0) { discard; }
    }
    vec4 c = texture(u_base_map, v_uv) * v_color;
    if (c.a < 0.01) { discard; }
    o_color = c;
}
";

// Native GPU point-cloud shaders (32-byte PointVertex: vec3 pos, float size, vec4 color).
#[cfg(feature = "extras")]
const VS_POINT: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
layout(location = 0) in vec4 a_pos_size;
layout(location = 1) in vec4 a_color;
out vec4 v_color;
out vec3 v_world;
void main() {
    gl_Position = u_vp * vec4(a_pos_size.xyz, 1.0);
    gl_PointSize = clamp(a_pos_size.w, 1.0, 128.0);
    v_color = a_color;
    v_world = a_pos_size.xyz;
}
";

#[cfg(feature = "extras")]
const FS_POINT: &str = r"#version 300 es
precision highp float;
layout(std140) uniform LightsBlock {
    vec4 _p[12];
    vec4 u_clip_planes[4];
    vec4 u_clip_shadow;
};
in vec4 v_color;
in vec3 v_world;
out vec4 o_color;
void main() {
    int cn = int(u_clip_shadow.x + 0.5);
    for (int ci = 0; ci < 4; ci++) {
        if (ci < cn && dot(vec4(v_world, 1.0), u_clip_planes[ci]) < 0.0) { discard; }
    }
    vec2 d = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(d, d);
    if (r2 > 1.0) { discard; }
    float aa = 1.0 - smoothstep(0.75, 1.0, r2);
    float a = v_color.a * aa;
    if (a < 0.004) { discard; }
    o_color = vec4(v_color.rgb, a);
}
";

// KSL custom material vertex templates (vertex displacement + world/local pass-through).
#[cfg(feature = "extras")]
const VS_MAIN_KSL: &str = r"#version 300 es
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
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
};
uniform float u_time;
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
out vec3 v_local_pos;
out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;
out vec4 v_color;
out float v_handed;
vec3 safe_unit(vec3 v) { return v * inversesqrt(max(1e-22, dot(v, v))); }
// __KSL_VERTEX_FN__
void main() {
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec3 world0 = (model * vec4(a_pos, 1.0)).xyz;
    vec3 wn = mat3(a_nx.xyz, a_ny.xyz, a_nz.xyz) * a_normal;
    vec3 wn_u = dot(wn, wn) > 1e-16 ? safe_unit(wn) : vec3(0.0, 1.0, 0.0);
    vec3 ksl_off = ksl_vertex_offset(a_pos, world0, wn_u, a_uv, a_color, u_time, u_custom_p0, u_custom_p1);
    vec3 world = world0 + ksl_off;
    gl_Position = u_vp * vec4(world, 1.0);
    v_local_pos = a_pos;
    v_world = world;
    v_normal = wn;
    v_uv = a_uv;
    v_color = a_color;
    v_handed = sign(dot(cross(a_m0.xyz, a_m1.xyz), a_m2.xyz));
}
";

#[cfg(feature = "extras")]
const VS_SKIN_KSL: &str = r"#version 300 es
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
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
};
layout(std140) uniform JointBlock {
    vec4 u_joints[768];
};
uniform float u_time;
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
out vec3 v_local_pos;
out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;
out vec4 v_color;
out float v_handed;
vec3 safe_unit(vec3 v) { return v * inversesqrt(max(1e-22, dot(v, v))); }
// __KSL_VERTEX_FN__
void main() {
    int j0 = int(a_joints.x) * 3;
    vec4 r0 = u_joints[j0], r1 = u_joints[j0 + 1], r2 = u_joints[j0 + 2];
    if (a_weights.y > 0.0) {
        int j1 = int(a_joints.y) * 3;
        r0 = r0 * a_weights.x + u_joints[j1] * a_weights.y;
        r1 = r1 * a_weights.x + u_joints[j1 + 1] * a_weights.y;
        r2 = r2 * a_weights.x + u_joints[j1 + 2] * a_weights.y;
        if (a_weights.z > 0.0) {
            int j2 = int(a_joints.z) * 3;
            r0 += u_joints[j2] * a_weights.z;
            r1 += u_joints[j2 + 1] * a_weights.z;
            r2 += u_joints[j2 + 2] * a_weights.z;
            if (a_weights.w > 0.0) {
                int j3 = int(a_joints.w) * 3;
                r0 += u_joints[j3] * a_weights.w;
                r1 += u_joints[j3 + 1] * a_weights.w;
                r2 += u_joints[j3 + 2] * a_weights.w;
            }
        }
    }
    vec4 p4 = vec4(a_pos, 1.0);
    vec3 posed_p = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
#ifdef KOMYO_SKIN_COFACTOR
    vec3 a = vec3(r0.x, r1.x, r2.x);
    vec3 b = vec3(r0.y, r1.y, r2.y);
    vec3 c = vec3(r0.z, r1.z, r2.z);
    vec3 sizes = max(max(abs(a), abs(b)), abs(c));
    float scale = max(max(sizes.x, sizes.y), sizes.z);
    float divisor = scale > 0.0 ? scale : 1.0;
    a /= divisor; b /= divisor; c /= divisor;
    mat3 cof = mat3(cross(b, c), cross(c, a), cross(a, b));
    float det = dot(a, cof[0]);
    vec3 n = det != 0.0 ? (cof * a_normal) * sign(det) : mat3(a, b, c) * a_normal;
    float mag = max(max(abs(n.x), abs(n.y)), abs(n.z));
    vec3 posed_n = mag > 0.0 ? safe_unit(n / mag) : a_normal;
#else
    vec3 nn = vec3(dot(r0.xyz, a_normal), dot(r1.xyz, a_normal), dot(r2.xyz, a_normal));
    vec3 posed_n = dot(nn, nn) > 1e-18 ? safe_unit(nn) : a_normal;
#endif

    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec3 world0 = (model * vec4(posed_p, 1.0)).xyz;
    vec3 wn = mat3(a_nx.xyz, a_ny.xyz, a_nz.xyz) * posed_n;
    vec3 wn_u = dot(wn, wn) > 1e-16 ? safe_unit(wn) : vec3(0.0, 1.0, 0.0);
    vec3 ksl_off = ksl_vertex_offset(posed_p, world0, wn_u, a_uv, a_color, u_time, u_custom_p0, u_custom_p1);
    vec3 world = world0 + ksl_off;
    gl_Position = u_vp * vec4(world, 1.0);
    v_local_pos = posed_p;
    v_world = world;
    v_normal = wn;
    v_uv = a_uv;
    v_color = a_color;
    v_handed = sign(dot(cross(a_m0.xyz, a_m1.xyz), a_m2.xyz));
}
";

// Automatic Mega-Buffer batching vertex shaders (per-vertex a_draw_id -> RGBA32F 7xN matrix texture).
#[cfg(feature = "extras")]
const VS_MEGA_LIT: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
uniform highp sampler2D u_mega_mat_tex;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 13) in float a_draw_id;
out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;
out vec4 v_color;
out float v_handed;
void main() {
    int row = int(a_draw_id + 0.5);
    vec4 m0 = texelFetch(u_mega_mat_tex, ivec2(0, row), 0);
    vec4 m1 = texelFetch(u_mega_mat_tex, ivec2(1, row), 0);
    vec4 m2 = texelFetch(u_mega_mat_tex, ivec2(2, row), 0);
    vec4 m3 = texelFetch(u_mega_mat_tex, ivec2(3, row), 0);
    vec4 nx = texelFetch(u_mega_mat_tex, ivec2(4, row), 0);
    vec4 ny = texelFetch(u_mega_mat_tex, ivec2(5, row), 0);
    vec4 nz = texelFetch(u_mega_mat_tex, ivec2(6, row), 0);
    mat4 model = mat4(m0, m1, m2, m3);
    vec4 p = model * vec4(a_pos, 1.0);
    gl_Position = u_vp * p;
    v_world = p.xyz;
    v_normal = mat3(nx.xyz, ny.xyz, nz.xyz) * a_normal;
    v_uv = a_uv;
    v_color = a_color;
    v_handed = sign(dot(cross(m0.xyz, m1.xyz), m2.xyz));
}
";

#[cfg(feature = "extras")]
const VS_MEGA_COLOR: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
uniform highp sampler2D u_mega_mat_tex;
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 13) in float a_draw_id;
out vec3 v_world;
out vec2 v_uv;
out vec4 v_color;
out float v_handed;
void main() {
    int row = int(a_draw_id + 0.5);
    vec4 m0 = texelFetch(u_mega_mat_tex, ivec2(0, row), 0);
    vec4 m1 = texelFetch(u_mega_mat_tex, ivec2(1, row), 0);
    vec4 m2 = texelFetch(u_mega_mat_tex, ivec2(2, row), 0);
    vec4 m3 = texelFetch(u_mega_mat_tex, ivec2(3, row), 0);
    mat4 model = mat4(m0, m1, m2, m3);
    vec4 p = model * vec4(a_pos, 1.0);
    gl_Position = u_vp * p;
    v_world = p.xyz;
    v_uv = a_uv;
    v_color = a_color;
    v_handed = sign(dot(cross(m0.xyz, m1.xyz), m2.xyz));
}
";

#[cfg(feature = "extras")]
const VS_MEGA_WIRE: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
uniform highp sampler2D u_mega_mat_tex;
layout(location = 0) in vec3 a_pos;
layout(location = 3) in vec4 a_color;
layout(location = 13) in float a_draw_id;
out vec3 v_color;
void main() {
    int row = int(a_draw_id + 0.5);
    vec4 m0 = texelFetch(u_mega_mat_tex, ivec2(0, row), 0);
    vec4 m1 = texelFetch(u_mega_mat_tex, ivec2(1, row), 0);
    vec4 m2 = texelFetch(u_mega_mat_tex, ivec2(2, row), 0);
    vec4 m3 = texelFetch(u_mega_mat_tex, ivec2(3, row), 0);
    gl_Position = u_vp * (mat4(m0, m1, m2, m3) * vec4(a_pos, 1.0));
    v_color = a_color.rgb;
}
";

#[cfg(feature = "extras")]
const VS_MEGA_SHADOW_OPAQUE: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
uniform highp sampler2D u_mega_mat_tex;
layout(location = 0) in vec3 a_pos;
layout(location = 13) in float a_draw_id;
void main() {
    int row = int(a_draw_id + 0.5);
    vec4 m0 = texelFetch(u_mega_mat_tex, ivec2(0, row), 0);
    vec4 m1 = texelFetch(u_mega_mat_tex, ivec2(1, row), 0);
    vec4 m2 = texelFetch(u_mega_mat_tex, ivec2(2, row), 0);
    vec4 m3 = texelFetch(u_mega_mat_tex, ivec2(3, row), 0);
    vec4 clip = u_light_vp * (mat4(m0, m1, m2, m3) * vec4(a_pos, 1.0));
    clip.z = clip.z * 2.0 - clip.w;
    gl_Position = clip;
}
";

#[cfg(feature = "extras")]
const VS_MEGA_SHADOW_ALPHA: &str = r"#version 300 es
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
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
};
uniform highp sampler2D u_mega_mat_tex;
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 13) in float a_draw_id;
out vec3 v_world;
out vec2 v_uv;
out float v_alpha;
void main() {
    int row = int(a_draw_id + 0.5);
    vec4 m0 = texelFetch(u_mega_mat_tex, ivec2(0, row), 0);
    vec4 m1 = texelFetch(u_mega_mat_tex, ivec2(1, row), 0);
    vec4 m2 = texelFetch(u_mega_mat_tex, ivec2(2, row), 0);
    vec4 m3 = texelFetch(u_mega_mat_tex, ivec2(3, row), 0);
    vec4 wp = mat4(m0, m1, m2, m3) * vec4(a_pos, 1.0);
    vec4 clip = u_light_vp * wp;
    clip.z = clip.z * 2.0 - clip.w;
    gl_Position = clip;
    v_world = wp.xyz;
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
    v_alpha = u_base.a * a_color.a;
}
";

// GPU Morph Targets vertex shaders (resident RGBA32F delta texture indexed by gl_VertexID,
// up to 256 targets with up to 32 simultaneously active sparse (target_idx, weight) pairs).
#[cfg(feature = "extras")]
const VS_MORPH_LIT: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
uniform highp sampler2D u_morph_tex;
uniform vec4 u_morph_pairs[16];
uniform ivec4 u_morph_info;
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
#ifdef KOMYO_MTOON_OUTLINE
layout(std140) uniform MaterialBlock {
    vec4 u_base; vec4 u_emission; vec4 u_options_m; vec4 u_flags; vec4 u_uv_rows[8];
    vec4 u_phys0; vec4 u_phys1; vec4 u_phys2; vec4 u_occ_uv[2]; vec4 u_phys3; vec4 u_phys4;
    vec4 u_phys5; vec4 u_stylized; vec4 u_custom_p0; vec4 u_custom_p1;
};
#endif
void main() {
    vec3 pos = a_pos;
    vec3 norm = a_normal;
    int vcount = u_morph_info.x;
    int active_n = u_morph_info.y;
    int has_norm = u_morph_info.z;
    int stride = u_morph_info.w;
    for (int p = 0; p < 32; p++) {
        if (p >= active_n) { break; }
        vec4 pair = u_morph_pairs[p >> 1];
        int tid = int((p & 1) == 0 ? pair.x : pair.z);
        float w = (p & 1) == 0 ? pair.y : pair.w;
        int idx = (tid * vcount + gl_VertexID) * stride;
        pos += texelFetch(u_morph_tex, ivec2(idx & 1023, idx >> 10), 0).xyz * w;
        if (has_norm > 0) {
            int nidx = idx + 1;
            norm += texelFetch(u_morph_tex, ivec2(nidx & 1023, nidx >> 10), 0).xyz * w;
        }
    }
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 p = model * vec4(pos, 1.0);
    vec3 wn = mat3(a_nx.xyz, a_ny.xyz, a_nz.xyz) * norm;
#ifdef KOMYO_MTOON_OUTLINE
    float wn_len = length(wn);
    if (wn_len > 1e-6) { p.xyz += (wn / wn_len) * u_phys4.w; }
#endif
    gl_Position = u_vp * p;
    v_world = p.xyz;
    v_normal = wn;
    v_uv = a_uv;
    v_color = a_color;
    v_handed = sign(dot(cross(a_m0.xyz, a_m1.xyz), a_m2.xyz));
}
";

#[cfg(feature = "extras")]
const VS_MORPH_COLOR: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
uniform highp sampler2D u_morph_tex;
uniform vec4 u_morph_pairs[16];
uniform ivec4 u_morph_info;
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
out vec3 v_world;
out vec2 v_uv;
out vec4 v_color;
out float v_handed;
void main() {
    vec3 pos = a_pos;
    int vcount = u_morph_info.x;
    int active_n = u_morph_info.y;
    int stride = u_morph_info.w;
    for (int p = 0; p < 32; p++) {
        if (p >= active_n) { break; }
        vec4 pair = u_morph_pairs[p >> 1];
        int tid = int((p & 1) == 0 ? pair.x : pair.z);
        float w = (p & 1) == 0 ? pair.y : pair.w;
        int idx = (tid * vcount + gl_VertexID) * stride;
        pos += texelFetch(u_morph_tex, ivec2(idx & 1023, idx >> 10), 0).xyz * w;
    }
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 p = model * vec4(pos, 1.0);
    gl_Position = u_vp * p;
    v_world = p.xyz;
    v_uv = a_uv;
    v_color = a_color;
    v_handed = sign(dot(cross(a_m0.xyz, a_m1.xyz), a_m2.xyz));
}
";

#[cfg(feature = "extras")]
const VS_MORPH_SHADOW_OPAQUE: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
uniform highp sampler2D u_morph_tex;
uniform vec4 u_morph_pairs[16];
uniform ivec4 u_morph_info;
layout(location = 0) in vec3 a_pos;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
void main() {
    vec3 pos = a_pos;
    int vcount = u_morph_info.x;
    int active_n = u_morph_info.y;
    int stride = u_morph_info.w;
    for (int p = 0; p < 32; p++) {
        if (p >= active_n) { break; }
        vec4 pair = u_morph_pairs[p >> 1];
        int tid = int((p & 1) == 0 ? pair.x : pair.z);
        float w = (p & 1) == 0 ? pair.y : pair.w;
        int idx = (tid * vcount + gl_VertexID) * stride;
        pos += texelFetch(u_morph_tex, ivec2(idx & 1023, idx >> 10), 0).xyz * w;
    }
    vec4 clip = u_light_vp * (mat4(a_m0, a_m1, a_m2, a_m3) * vec4(pos, 1.0));
    clip.z = clip.z * 2.0 - clip.w;
    gl_Position = clip;
}
";

#[cfg(feature = "extras")]
const VS_MORPH_SHADOW_ALPHA: &str = r"#version 300 es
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
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
};
uniform highp sampler2D u_morph_tex;
uniform vec4 u_morph_pairs[16];
uniform ivec4 u_morph_info;
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
out vec3 v_world;
out vec2 v_uv;
out float v_alpha;
void main() {
    vec3 pos = a_pos;
    int vcount = u_morph_info.x;
    int active_n = u_morph_info.y;
    int stride = u_morph_info.w;
    for (int p = 0; p < 32; p++) {
        if (p >= active_n) { break; }
        vec4 pair = u_morph_pairs[p >> 1];
        int tid = int((p & 1) == 0 ? pair.x : pair.z);
        float w = (p & 1) == 0 ? pair.y : pair.w;
        int idx = (tid * vcount + gl_VertexID) * stride;
        pos += texelFetch(u_morph_tex, ivec2(idx & 1023, idx >> 10), 0).xyz * w;
    }
    vec4 wp = mat4(a_m0, a_m1, a_m2, a_m3) * vec4(pos, 1.0);
    vec4 clip = u_light_vp * wp;
    clip.z = clip.z * 2.0 - clip.w;
    gl_Position = clip;
    v_world = wp.xyz;
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
    v_alpha = u_base.a * a_color.a;
}
";

// Simultaneous GPU Skinning + 256 Sparse GPU Morph Targets vertex shaders.
#[cfg(feature = "extras")]
const VS_SKIN_MORPH: &str = r"#version 300 es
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
    vec4 u_joints[768];
};
uniform highp sampler2D u_morph_tex;
uniform vec4 u_morph_pairs[16];
uniform ivec4 u_morph_info;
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
invariant gl_Position;
#ifdef KOMYO_MTOON_OUTLINE
layout(std140) uniform MaterialBlock {
    vec4 u_base; vec4 u_emission; vec4 u_options_m; vec4 u_flags; vec4 u_uv_rows[8];
    vec4 u_phys0; vec4 u_phys1; vec4 u_phys2; vec4 u_occ_uv[2]; vec4 u_phys3; vec4 u_phys4;
    vec4 u_phys5; vec4 u_stylized; vec4 u_custom_p0; vec4 u_custom_p1;
};
#endif
vec3 safe_unit(vec3 v) { return v * inversesqrt(max(1e-22, dot(v, v))); }
void main() {
    vec3 pos = a_pos;
    vec3 norm = a_normal;
    int vcount = u_morph_info.x;
    int active_n = u_morph_info.y;
    int has_norm = u_morph_info.z;
    int stride = u_morph_info.w;
    for (int p = 0; p < 32; p++) {
        if (p >= active_n) { break; }
        vec4 pair = u_morph_pairs[p >> 1];
        int tid = int((p & 1) == 0 ? pair.x : pair.z);
        float w = (p & 1) == 0 ? pair.y : pair.w;
        int idx = (tid * vcount + gl_VertexID) * stride;
        pos += texelFetch(u_morph_tex, ivec2(idx & 1023, idx >> 10), 0).xyz * w;
        if (has_norm > 0) {
            int nidx = idx + 1;
            norm += texelFetch(u_morph_tex, ivec2(nidx & 1023, nidx >> 10), 0).xyz * w;
        }
    }
    if (has_norm > 0) {
        norm = dot(norm, norm) > 1e-12 ? safe_unit(norm) : a_normal;
    }

    int j0 = int(a_joints.x) * 3;
    vec4 r0 = u_joints[j0], r1 = u_joints[j0 + 1], r2 = u_joints[j0 + 2];
    if (a_weights.y > 0.0) {
        int j1 = int(a_joints.y) * 3;
        r0 = r0 * a_weights.x + u_joints[j1] * a_weights.y;
        r1 = r1 * a_weights.x + u_joints[j1 + 1] * a_weights.y;
        r2 = r2 * a_weights.x + u_joints[j1 + 2] * a_weights.y;
        if (a_weights.z > 0.0) {
            int j2 = int(a_joints.z) * 3;
            r0 += u_joints[j2] * a_weights.z;
            r1 += u_joints[j2 + 1] * a_weights.z;
            r2 += u_joints[j2 + 2] * a_weights.z;
            if (a_weights.w > 0.0) {
                int j3 = int(a_joints.w) * 3;
                r0 += u_joints[j3] * a_weights.w;
                r1 += u_joints[j3 + 1] * a_weights.w;
                r2 += u_joints[j3 + 2] * a_weights.w;
            }
        }
    }
    vec4 p4 = vec4(pos, 1.0);
    vec3 posed_p = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
#ifdef KOMYO_SKIN_COFACTOR
    vec3 a = vec3(r0.x, r1.x, r2.x);
    vec3 b = vec3(r0.y, r1.y, r2.y);
    vec3 c = vec3(r0.z, r1.z, r2.z);
    vec3 sizes = max(max(abs(a), abs(b)), abs(c));
    float scale = max(max(sizes.x, sizes.y), sizes.z);
    float divisor = scale > 0.0 ? scale : 1.0;
    a /= divisor; b /= divisor; c /= divisor;
    mat3 cof = mat3(cross(b, c), cross(c, a), cross(a, b));
    float det = dot(a, cof[0]);
    vec3 n = det != 0.0 ? (cof * norm) * sign(det) : mat3(a, b, c) * norm;
    float mag = max(max(abs(n.x), abs(n.y)), abs(n.z));
    vec3 posed_n = mag > 0.0 ? safe_unit(n / mag) : norm;
#else
    vec3 nn = vec3(dot(r0.xyz, norm), dot(r1.xyz, norm), dot(r2.xyz, norm));
    vec3 posed_n = dot(nn, nn) > 1e-18 ? safe_unit(nn) : norm;
#endif

    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 wp = model * vec4(posed_p, 1.0);
    vec3 wn = mat3(a_nx.xyz, a_ny.xyz, a_nz.xyz) * posed_n;
#ifdef KOMYO_MTOON_OUTLINE
    float wn_len = length(wn);
    if (wn_len > 1e-6) { wp.xyz += (wn / wn_len) * u_phys4.w; }
#endif
    gl_Position = u_vp * wp;
    v_world = wp.xyz;
    v_normal = wn;
    v_uv = a_uv;
    v_color = a_color;
    v_handed = sign(dot(cross(a_m0.xyz, a_m1.xyz), a_m2.xyz));
}
";

#[cfg(feature = "extras")]
const VS_SKIN_MORPH_COLOR: &str = r"#version 300 es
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
    vec4 u_joints[768];
};
uniform highp sampler2D u_morph_tex;
uniform vec4 u_morph_pairs[16];
uniform ivec4 u_morph_info;
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
out vec3 v_world;
out vec2 v_uv;
out vec4 v_color;
out float v_handed;
void main() {
    vec3 pos = a_pos;
    int vcount = u_morph_info.x;
    int active_n = u_morph_info.y;
    int stride = u_morph_info.w;
    for (int p = 0; p < 32; p++) {
        if (p >= active_n) { break; }
        vec4 pair = u_morph_pairs[p >> 1];
        int tid = int((p & 1) == 0 ? pair.x : pair.z);
        float w = (p & 1) == 0 ? pair.y : pair.w;
        int idx = (tid * vcount + gl_VertexID) * stride;
        pos += texelFetch(u_morph_tex, ivec2(idx & 1023, idx >> 10), 0).xyz * w;
    }
    vec4 p4 = vec4(pos, 1.0);
    int j0 = int(a_joints.x) * 3;
    vec4 r0 = u_joints[j0], r1 = u_joints[j0 + 1], r2 = u_joints[j0 + 2];
    if (a_weights.y > 0.0) {
        int j1 = int(a_joints.y) * 3;
        r0 = r0 * a_weights.x + u_joints[j1] * a_weights.y;
        r1 = r1 * a_weights.x + u_joints[j1 + 1] * a_weights.y;
        r2 = r2 * a_weights.x + u_joints[j1 + 2] * a_weights.y;
        if (a_weights.z > 0.0) {
            int j2 = int(a_joints.z) * 3;
            r0 += u_joints[j2] * a_weights.z;
            r1 += u_joints[j2 + 1] * a_weights.z;
            r2 += u_joints[j2 + 2] * a_weights.z;
            if (a_weights.w > 0.0) {
                int j3 = int(a_joints.w) * 3;
                r0 += u_joints[j3] * a_weights.w;
                r1 += u_joints[j3 + 1] * a_weights.w;
                r2 += u_joints[j3 + 2] * a_weights.w;
            }
        }
    }
    vec3 posed = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
    mat4 model = mat4(a_m0, a_m1, a_m2, a_m3);
    vec4 wp = model * vec4(posed, 1.0);
    gl_Position = u_vp * wp;
    v_world = wp.xyz;
    v_uv = a_uv;
    v_color = a_color;
    v_handed = sign(dot(cross(a_m0.xyz, a_m1.xyz), a_m2.xyz));
}
";

#[cfg(feature = "extras")]
const VS_SKIN_MORPH_SHADOW_OPAQUE: &str = r"#version 300 es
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
    vec4 u_joints[768];
};
uniform highp sampler2D u_morph_tex;
uniform vec4 u_morph_pairs[16];
uniform ivec4 u_morph_info;
layout(location = 0) in vec3 a_pos;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
void main() {
    vec3 pos = a_pos;
    int vcount = u_morph_info.x;
    int active_n = u_morph_info.y;
    int stride = u_morph_info.w;
    for (int p = 0; p < 32; p++) {
        if (p >= active_n) { break; }
        vec4 pair = u_morph_pairs[p >> 1];
        int tid = int((p & 1) == 0 ? pair.x : pair.z);
        float w = (p & 1) == 0 ? pair.y : pair.w;
        int idx = (tid * vcount + gl_VertexID) * stride;
        pos += texelFetch(u_morph_tex, ivec2(idx & 1023, idx >> 10), 0).xyz * w;
    }
    vec4 p4 = vec4(pos, 1.0);
    int j0 = int(a_joints.x) * 3;
    vec4 r0 = u_joints[j0], r1 = u_joints[j0 + 1], r2 = u_joints[j0 + 2];
    if (a_weights.y > 0.0) {
        int j1 = int(a_joints.y) * 3;
        r0 = r0 * a_weights.x + u_joints[j1] * a_weights.y;
        r1 = r1 * a_weights.x + u_joints[j1 + 1] * a_weights.y;
        r2 = r2 * a_weights.x + u_joints[j1 + 2] * a_weights.y;
        if (a_weights.z > 0.0) {
            int j2 = int(a_joints.z) * 3;
            r0 += u_joints[j2] * a_weights.z;
            r1 += u_joints[j2 + 1] * a_weights.z;
            r2 += u_joints[j2 + 2] * a_weights.z;
            if (a_weights.w > 0.0) {
                int j3 = int(a_joints.w) * 3;
                r0 += u_joints[j3] * a_weights.w;
                r1 += u_joints[j3 + 1] * a_weights.w;
                r2 += u_joints[j3 + 2] * a_weights.w;
            }
        }
    }
    vec3 posed = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
    vec4 clip = u_light_vp * (mat4(a_m0, a_m1, a_m2, a_m3) * vec4(posed, 1.0));
    clip.z = clip.z * 2.0 - clip.w;
    gl_Position = clip;
}
";

#[cfg(feature = "extras")]
const VS_SKIN_MORPH_SHADOW_ALPHA: &str = r"#version 300 es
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
    vec4 u_phys0;
    vec4 u_phys1;
    vec4 u_phys2;
    vec4 u_occ_uv[2];
    vec4 u_phys3;
    vec4 u_phys4;
    vec4 u_phys5;
    vec4 u_stylized;
    vec4 u_custom_p0;
    vec4 u_custom_p1;
};
layout(std140) uniform JointBlock {
    vec4 u_joints[768];
};
uniform highp sampler2D u_morph_tex;
uniform vec4 u_morph_pairs[16];
uniform ivec4 u_morph_info;
layout(location = 0) in vec3 a_pos;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
out vec3 v_world;
out vec2 v_uv;
out float v_alpha;
void main() {
    vec3 pos = a_pos;
    int vcount = u_morph_info.x;
    int active_n = u_morph_info.y;
    int stride = u_morph_info.w;
    for (int p = 0; p < 32; p++) {
        if (p >= active_n) { break; }
        vec4 pair = u_morph_pairs[p >> 1];
        int tid = int((p & 1) == 0 ? pair.x : pair.z);
        float w = (p & 1) == 0 ? pair.y : pair.w;
        int idx = (tid * vcount + gl_VertexID) * stride;
        pos += texelFetch(u_morph_tex, ivec2(idx & 1023, idx >> 10), 0).xyz * w;
    }
    vec4 p4 = vec4(pos, 1.0);
    int j0 = int(a_joints.x) * 3;
    vec4 r0 = u_joints[j0], r1 = u_joints[j0 + 1], r2 = u_joints[j0 + 2];
    if (a_weights.y > 0.0) {
        int j1 = int(a_joints.y) * 3;
        r0 = r0 * a_weights.x + u_joints[j1] * a_weights.y;
        r1 = r1 * a_weights.x + u_joints[j1 + 1] * a_weights.y;
        r2 = r2 * a_weights.x + u_joints[j1 + 2] * a_weights.y;
        if (a_weights.z > 0.0) {
            int j2 = int(a_joints.z) * 3;
            r0 += u_joints[j2] * a_weights.z;
            r1 += u_joints[j2 + 1] * a_weights.z;
            r2 += u_joints[j2 + 2] * a_weights.z;
            if (a_weights.w > 0.0) {
                int j3 = int(a_joints.w) * 3;
                r0 += u_joints[j3] * a_weights.w;
                r1 += u_joints[j3 + 1] * a_weights.w;
                r2 += u_joints[j3 + 2] * a_weights.w;
            }
        }
    }
    vec3 posed = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
    vec4 wp = mat4(a_m0, a_m1, a_m2, a_m3) * vec4(posed, 1.0);
    vec4 clip = u_light_vp * wp;
    clip.z = clip.z * 2.0 - clip.w;
    gl_Position = clip;
    v_world = wp.xyz;
    vec3 q = vec3(a_uv, 1.0);
    v_uv = vec2(dot(u_uv_rows[0].xyz, q), dot(u_uv_rows[1].xyz, q));
    v_alpha = u_base.a * a_color.a;
}
";

// Dual-paraboloid omnidirectional point-light shadow pass shaders (front+back hemispheres).
#[cfg(feature = "extras")]
const VS_POINT_SHADOW: &str = r"#version 300 es
precision highp float;
layout(std140) uniform LightsBlock {
    vec4 u_light_meta;
    vec4 u_ambient_sky;
    vec4 u_ambient_gnd;
    vec4 u_fog_color;
    vec4 u_fog_params;
    vec4 u_sky_color;
    vec4 u_sun_dir;
    vec4 u_post_params;
    vec4 u_post_extra;
    vec4 u_ssao_dof;
    vec4 u_grade_dof;
    vec4 u_hdr_env_params;
    vec4 u_clip_planes[4];
    vec4 u_clip_shadow;
    vec4 u_point_shadow_pos;
    vec4 u_point_shadow_cfg;
    vec4 u_csm_splits;
    mat4 u_csm_vp[3];
    vec4 u_sh9[9];
};
uniform float u_hemi_sign;
layout(location = 0) in vec3 a_pos;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
out vec3 v_world;
out vec3 v_rel;
out float v_hemi_z;
void main() {
    vec3 wp = (mat4(a_m0, a_m1, a_m2, a_m3) * vec4(a_pos, 1.0)).xyz;
    vec3 rel = wp - u_point_shadow_pos.xyz;
    vec3 p = vec3(rel.x, rel.y, rel.z * u_hemi_sign);
    float len = length(p);
    vec3 dir = p / max(len, 1e-5);
    float denom = dir.z + 1.0;
    vec2 para = denom > 0.05 ? (dir.xy / denom) : (normalize(dir.xy + vec2(1e-5, 0.0)) * 20.0);
    float depth01 = clamp(len / max(u_point_shadow_cfg.x, 0.5), 0.0, 1.0);
    gl_Position = vec4(para * 0.98, depth01 * 2.0 - 1.0, 1.0);
    v_world = wp;
    v_rel = rel;
    v_hemi_z = p.z;
}
";

#[cfg(feature = "extras")]
const VS_SKIN_POINT_SHADOW: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform JointBlock {
    vec4 u_joints[768];
};
layout(std140) uniform LightsBlock {
    vec4 u_light_meta;
    vec4 u_ambient_sky;
    vec4 u_ambient_gnd;
    vec4 u_fog_color;
    vec4 u_fog_params;
    vec4 u_sky_color;
    vec4 u_sun_dir;
    vec4 u_post_params;
    vec4 u_post_extra;
    vec4 u_ssao_dof;
    vec4 u_grade_dof;
    vec4 u_hdr_env_params;
    vec4 u_clip_planes[4];
    vec4 u_clip_shadow;
    vec4 u_point_shadow_pos;
    vec4 u_point_shadow_cfg;
    vec4 u_csm_splits;
    mat4 u_csm_vp[3];
    vec4 u_sh9[9];
};
uniform float u_hemi_sign;
layout(location = 0) in vec3 a_pos;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
out vec3 v_world;
out vec3 v_rel;
out float v_hemi_z;
void main() {
    vec4 p4 = vec4(a_pos, 1.0);
    int j0 = int(a_joints.x) * 3;
    vec4 r0 = u_joints[j0], r1 = u_joints[j0 + 1], r2 = u_joints[j0 + 2];
    if (a_weights.y > 0.0) {
        int j1 = int(a_joints.y) * 3;
        r0 = r0 * a_weights.x + u_joints[j1] * a_weights.y;
        r1 = r1 * a_weights.x + u_joints[j1 + 1] * a_weights.y;
        r2 = r2 * a_weights.x + u_joints[j1 + 2] * a_weights.y;
        if (a_weights.z > 0.0) {
            int j2 = int(a_joints.z) * 3;
            r0 += u_joints[j2] * a_weights.z;
            r1 += u_joints[j2 + 1] * a_weights.z;
            r2 += u_joints[j2 + 2] * a_weights.z;
            if (a_weights.w > 0.0) {
                int j3 = int(a_joints.w) * 3;
                r0 += u_joints[j3] * a_weights.w;
                r1 += u_joints[j3 + 1] * a_weights.w;
                r2 += u_joints[j3 + 2] * a_weights.w;
            }
        }
    }
    vec3 posed = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
    vec3 wp = (mat4(a_m0, a_m1, a_m2, a_m3) * vec4(posed, 1.0)).xyz;
    vec3 rel = wp - u_point_shadow_pos.xyz;
    vec3 p = vec3(rel.x, rel.y, rel.z * u_hemi_sign);
    float len = length(p);
    vec3 dir = p / max(len, 1e-5);
    float denom = dir.z + 1.0;
    vec2 para = denom > 0.05 ? (dir.xy / denom) : (normalize(dir.xy + vec2(1e-5, 0.0)) * 20.0);
    float depth01 = clamp(len / max(u_point_shadow_cfg.x, 0.5), 0.0, 1.0);
    gl_Position = vec4(para * 0.98, depth01 * 2.0 - 1.0, 1.0);
    v_world = wp;
    v_rel = rel;
    v_hemi_z = p.z;
}
";

#[cfg(feature = "extras")]
const VS_MEGA_POINT_SHADOW: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform LightsBlock {
    vec4 u_light_meta;
    vec4 u_ambient_sky;
    vec4 u_ambient_gnd;
    vec4 u_fog_color;
    vec4 u_fog_params;
    vec4 u_sky_color;
    vec4 u_sun_dir;
    vec4 u_post_params;
    vec4 u_post_extra;
    vec4 u_ssao_dof;
    vec4 u_grade_dof;
    vec4 u_hdr_env_params;
    vec4 u_clip_planes[4];
    vec4 u_clip_shadow;
    vec4 u_point_shadow_pos;
    vec4 u_point_shadow_cfg;
    vec4 u_csm_splits;
    mat4 u_csm_vp[3];
    vec4 u_sh9[9];
};
uniform highp sampler2D u_mega_mat_tex;
uniform float u_hemi_sign;
layout(location = 0) in vec3 a_pos;
layout(location = 13) in float a_draw_id;
out vec3 v_world;
out vec3 v_rel;
out float v_hemi_z;
void main() {
    int row = int(a_draw_id + 0.5);
    vec4 m0 = texelFetch(u_mega_mat_tex, ivec2(0, row), 0);
    vec4 m1 = texelFetch(u_mega_mat_tex, ivec2(1, row), 0);
    vec4 m2 = texelFetch(u_mega_mat_tex, ivec2(2, row), 0);
    vec4 m3 = texelFetch(u_mega_mat_tex, ivec2(3, row), 0);
    vec3 wp = (mat4(m0, m1, m2, m3) * vec4(a_pos, 1.0)).xyz;
    vec3 rel = wp - u_point_shadow_pos.xyz;
    vec3 p = vec3(rel.x, rel.y, rel.z * u_hemi_sign);
    float len = length(p);
    vec3 dir = p / max(len, 1e-5);
    float denom = dir.z + 1.0;
    vec2 para = denom > 0.05 ? (dir.xy / denom) : (normalize(dir.xy + vec2(1e-5, 0.0)) * 20.0);
    float depth01 = clamp(len / max(u_point_shadow_cfg.x, 0.5), 0.0, 1.0);
    gl_Position = vec4(para * 0.98, depth01 * 2.0 - 1.0, 1.0);
    v_world = wp;
    v_rel = rel;
    v_hemi_z = p.z;
}
";

#[cfg(feature = "extras")]
const VS_MORPH_POINT_SHADOW: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform LightsBlock {
    vec4 u_light_meta;
    vec4 u_ambient_sky;
    vec4 u_ambient_gnd;
    vec4 u_fog_color;
    vec4 u_fog_params;
    vec4 u_sky_color;
    vec4 u_sun_dir;
    vec4 u_post_params;
    vec4 u_post_extra;
    vec4 u_ssao_dof;
    vec4 u_grade_dof;
    vec4 u_hdr_env_params;
    vec4 u_clip_planes[4];
    vec4 u_clip_shadow;
    vec4 u_point_shadow_pos;
    vec4 u_point_shadow_cfg;
    vec4 u_csm_splits;
    mat4 u_csm_vp[3];
    vec4 u_sh9[9];
};
uniform highp sampler2D u_morph_tex;
uniform vec4 u_morph_pairs[16];
uniform ivec4 u_morph_info;
uniform float u_hemi_sign;
layout(location = 0) in vec3 a_pos;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
out vec3 v_world;
out vec3 v_rel;
out float v_hemi_z;
void main() {
    vec3 pos = a_pos;
    int vcount = u_morph_info.x;
    int active_n = u_morph_info.y;
    int stride = u_morph_info.w;
    for (int p = 0; p < 32; p++) {
        if (p >= active_n) { break; }
        vec4 pair = u_morph_pairs[p >> 1];
        int tid = int((p & 1) == 0 ? pair.x : pair.z);
        float w = (p & 1) == 0 ? pair.y : pair.w;
        int idx = (tid * vcount + gl_VertexID) * stride;
        pos += texelFetch(u_morph_tex, ivec2(idx & 1023, idx >> 10), 0).xyz * w;
    }
    vec3 wp = (mat4(a_m0, a_m1, a_m2, a_m3) * vec4(pos, 1.0)).xyz;
    vec3 rel = wp - u_point_shadow_pos.xyz;
    vec3 p = vec3(rel.x, rel.y, rel.z * u_hemi_sign);
    float len = length(p);
    vec3 dir = p / max(len, 1e-5);
    float denom = dir.z + 1.0;
    vec2 para = denom > 0.05 ? (dir.xy / denom) : (normalize(dir.xy + vec2(1e-5, 0.0)) * 20.0);
    float depth01 = clamp(len / max(u_point_shadow_cfg.x, 0.5), 0.0, 1.0);
    gl_Position = vec4(para * 0.98, depth01 * 2.0 - 1.0, 1.0);
    v_world = wp;
    v_rel = rel;
    v_hemi_z = p.z;
}
";

#[cfg(feature = "extras")]
const VS_SKIN_MORPH_POINT_SHADOW: &str = r"#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform JointBlock {
    vec4 u_joints[768];
};
layout(std140) uniform LightsBlock {
    vec4 u_light_meta;
    vec4 u_ambient_sky;
    vec4 u_ambient_gnd;
    vec4 u_fog_color;
    vec4 u_fog_params;
    vec4 u_sky_color;
    vec4 u_sun_dir;
    vec4 u_post_params;
    vec4 u_post_extra;
    vec4 u_ssao_dof;
    vec4 u_grade_dof;
    vec4 u_hdr_env_params;
    vec4 u_clip_planes[4];
    vec4 u_clip_shadow;
    vec4 u_point_shadow_pos;
    vec4 u_point_shadow_cfg;
    vec4 u_csm_splits;
    mat4 u_csm_vp[3];
    vec4 u_sh9[9];
};
uniform highp sampler2D u_morph_tex;
uniform vec4 u_morph_pairs[16];
uniform ivec4 u_morph_info;
uniform float u_hemi_sign;
layout(location = 0) in vec3 a_pos;
layout(location = 4) in vec4 a_m0;
layout(location = 5) in vec4 a_m1;
layout(location = 6) in vec4 a_m2;
layout(location = 7) in vec4 a_m3;
layout(location = 11) in uvec4 a_joints;
layout(location = 12) in vec4 a_weights;
out vec3 v_world;
out vec3 v_rel;
out float v_hemi_z;
void main() {
    vec3 pos = a_pos;
    int vcount = u_morph_info.x;
    int active_n = u_morph_info.y;
    int stride = u_morph_info.w;
    for (int p = 0; p < 32; p++) {
        if (p >= active_n) { break; }
        vec4 pair = u_morph_pairs[p >> 1];
        int tid = int((p & 1) == 0 ? pair.x : pair.z);
        float w = (p & 1) == 0 ? pair.y : pair.w;
        int idx = (tid * vcount + gl_VertexID) * stride;
        pos += texelFetch(u_morph_tex, ivec2(idx & 1023, idx >> 10), 0).xyz * w;
    }
    vec4 p4 = vec4(pos, 1.0);
    int j0 = int(a_joints.x) * 3;
    vec4 r0 = u_joints[j0], r1 = u_joints[j0 + 1], r2 = u_joints[j0 + 2];
    if (a_weights.y > 0.0) {
        int j1 = int(a_joints.y) * 3;
        r0 = r0 * a_weights.x + u_joints[j1] * a_weights.y;
        r1 = r1 * a_weights.x + u_joints[j1 + 1] * a_weights.y;
        r2 = r2 * a_weights.x + u_joints[j1 + 2] * a_weights.y;
        if (a_weights.z > 0.0) {
            int j2 = int(a_joints.z) * 3;
            r0 += u_joints[j2] * a_weights.z;
            r1 += u_joints[j2 + 1] * a_weights.z;
            r2 += u_joints[j2 + 2] * a_weights.z;
            if (a_weights.w > 0.0) {
                int j3 = int(a_joints.w) * 3;
                r0 += u_joints[j3] * a_weights.w;
                r1 += u_joints[j3 + 1] * a_weights.w;
                r2 += u_joints[j3 + 2] * a_weights.w;
            }
        }
    }
    vec3 posed = vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
    vec3 wp = (mat4(a_m0, a_m1, a_m2, a_m3) * vec4(posed, 1.0)).xyz;
    vec3 rel = wp - u_point_shadow_pos.xyz;
    vec3 p = vec3(rel.x, rel.y, rel.z * u_hemi_sign);
    float len = length(p);
    vec3 dir = p / max(len, 1e-5);
    float denom = dir.z + 1.0;
    vec2 para = denom > 0.05 ? (dir.xy / denom) : (normalize(dir.xy + vec2(1e-5, 0.0)) * 20.0);
    float depth01 = clamp(len / max(u_point_shadow_cfg.x, 0.5), 0.0, 1.0);
    gl_Position = vec4(para * 0.98, depth01 * 2.0 - 1.0, 1.0);
    v_world = wp;
    v_rel = rel;
    v_hemi_z = p.z;
}
";

#[cfg(feature = "extras")]
const FS_POINT_SHADOW: &str = r"#version 300 es
precision highp float;
layout(std140) uniform LightsBlock {
    vec4 u_light_meta;
    vec4 u_ambient_sky;
    vec4 u_ambient_gnd;
    vec4 u_fog_color;
    vec4 u_fog_params;
    vec4 u_sky_color;
    vec4 u_sun_dir;
    vec4 u_post_params;
    vec4 u_post_extra;
    vec4 u_ssao_dof;
    vec4 u_grade_dof;
    vec4 u_hdr_env_params;
    vec4 u_clip_planes[4];
    vec4 u_clip_shadow;
    vec4 u_point_shadow_pos;
    vec4 u_point_shadow_cfg;
    vec4 u_csm_splits;
    mat4 u_csm_vp[3];
    vec4 u_sh9[9];
};
in vec3 v_world;
in vec3 v_rel;
in float v_hemi_z;
void main() {
    float len = length(v_rel);
    if (v_hemi_z < -0.15 * len) { discard; }
    if (u_clip_shadow.x > 0.5) {
        for (int i = 0; i < 4; i++) {
            if (float(i) < u_clip_shadow.x && dot(v_world, u_clip_planes[i].xyz) + u_clip_planes[i].w < 0.0) {
                discard;
            }
        }
    }
    gl_FragDepth = clamp(len / max(u_point_shadow_cfg.x, 0.5), 0.0, 1.0);
}
";

// Native 3D Gaussian Splatting EWA shaders (64-byte SplatGpuInstance, 1 instanced TRIANGLE_STRIP draw).
#[cfg(feature = "extras")]
const VS_SPLAT: &str = r"#version 300 es
precision highp float;
layout(std140) uniform FrameBlock {
    mat4 u_vp;
    mat4 u_light_vp;
    vec4 u_eye;
    vec4 u_sun;
    vec4 u_options;
};
uniform mat4 u_splat_view;
uniform vec4 u_splat_proj;
layout(location = 1) in vec4 a_pos_opacity;
layout(location = 2) in vec4 a_cov_a;
layout(location = 3) in vec4 a_cov_b;
layout(location = 4) in vec4 a_color;
out vec2 v_local;
out vec4 v_color;
void main() {
    vec2 corner = vec2(
        (gl_VertexID & 1) == 0 ? -1.0 : 1.0,
        (gl_VertexID & 2) == 0 ? -1.0 : 1.0
    );
    vec4 center_clip = u_vp * vec4(a_pos_opacity.xyz, 1.0);
    if (center_clip.w <= 1e-4 || a_pos_opacity.w <= 0.002) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        v_local = vec2(10.0);
        v_color = vec4(0.0);
        return;
    }

    vec3 view_p = (u_splat_view * vec4(a_pos_opacity.xyz, 1.0)).xyz;
    float fx = u_splat_proj.x;
    float fy = u_splat_proj.y;
    float vp_w = max(u_splat_proj.z, 1.0);
    float vp_h = max(u_splat_proj.w, 1.0);

    mat3 J;
    if (fx > 0.0) {
        float tz = max(-view_p.z, 0.05);
        float lim_x = 1.3 * (0.5 * vp_w / fx);
        float lim_y = 1.3 * (0.5 * vp_h / fy);
        float tx = clamp(view_p.x / tz, -lim_x, lim_x) * tz;
        float ty = clamp(view_p.y / tz, -lim_y, lim_y) * tz;
        J = mat3(
            fx / tz, 0.0, 0.0,
            0.0, fy / tz, 0.0,
            fx * tx / (tz * tz), fy * ty / (tz * tz), 0.0
        );
    } else {
        float ox = -fx;
        float oy = -fy;
        J = mat3(
            ox, 0.0, 0.0,
            0.0, oy, 0.0,
            0.0, 0.0, 0.0
        );
    }

    mat3 W = mat3(u_splat_view);
    mat3 Vrk = mat3(
        a_cov_a.x, a_cov_a.y, a_cov_a.z,
        a_cov_a.y, a_cov_a.w, a_cov_b.x,
        a_cov_a.z, a_cov_b.x, a_cov_b.y
    );
    mat3 T = J * W;
    mat3 cov = T * Vrk * transpose(T);

    float a = cov[0][0] + 0.3;
    float b = cov[0][1];
    float d = cov[1][1] + 0.3;
    float mid = 0.5 * (a + d);
    float det = a * d - b * b;
    float disc = sqrt(max(0.1, mid * mid - det));
    float lambda1 = max(mid + disc, 0.1);
    float lambda2 = max(mid - disc, 0.1);

    vec2 major_dir = (abs(b) > 1e-6 || lambda1 > a + 1e-6)
        ? normalize(vec2(b, lambda1 - a))
        : vec2(1.0, 0.0);
    vec2 minor_dir = vec2(-major_dir.y, major_dir.x);
    float sigma_cut = min(3.0, sqrt(max(2.0 * log(max(a_pos_opacity.w * 255.0, 1.0)), 0.0)));
    float r1 = min(sigma_cut * sqrt(lambda1), max(vp_w, vp_h));
    float r2 = min(sigma_cut * sqrt(lambda2), max(vp_w, vp_h));

    vec2 px_off = corner.x * major_dir * r1 + corner.y * minor_dir * r2;
    vec2 ndc_off = vec2(px_off.x * (2.0 / vp_w), -px_off.y * (2.0 / vp_h));
    gl_Position = vec4(center_clip.xy + ndc_off * center_clip.w, center_clip.z, center_clip.w);
    v_local = corner * sigma_cut;
    v_color = vec4(a_color.rgb, a_pos_opacity.w);
}
";

#[cfg(feature = "extras")]
const FS_SPLAT: &str = r"#version 300 es
precision highp float;
in vec2 v_local;
in vec4 v_color;
out vec4 o_color;
void main() {
    float r2 = dot(v_local, v_local);
    if (r2 > 9.0) { discard; }
    float alpha = v_color.a * exp(-0.5 * r2);
    if (alpha < (1.0 / 255.0)) { discard; }
    o_color = vec4(v_color.rgb, alpha);
}
";

// Weighted Blended OIT (McGuire-Bavoil log-revealage single-blend composite pass).
#[cfg(feature = "extras")]
const FS_WBOIT_COMPOSITE: &str = r"#version 300 es
precision highp float;
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
out vec4 o_color;
void main() {
    ivec2 xy = ivec2(gl_FragCoord.xy);
    vec4 accum = texelFetch(u_scene, xy, 0);
    float neg_log_reveal = texelFetch(u_bloom, xy, 0).r;
    if (accum.a < 1e-5 && neg_log_reveal < 1e-5) {
        discard;
    }
    float reveal = exp(-max(neg_log_reveal, 0.0));
    vec3 avg_col = accum.rgb / max(accum.a, 1e-5);
    o_color = vec4(avg_col, clamp(1.0 - reveal, 0.0, 1.0));
}
";
