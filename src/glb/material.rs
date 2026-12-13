use std::io::Cursor;

use anyhow::{Context, Result, bail, ensure};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits};
use serde::Deserialize;

use super::Importer;
use crate::{Material, Texture, TextureRef};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Image {
    buffer_view: usize,
    mime_type: String,
}

#[derive(Deserialize)]
pub(super) struct Source {
    source: Option<usize>,
    #[serde(default)]
    extensions: Webp,
}

#[derive(Default, Deserialize)]
struct Webp {
    #[serde(rename = "EXT_texture_webp")]
    webp: Option<ImageIndex>,
}

#[derive(Deserialize)]
struct ImageIndex {
    source: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Map {
    index: usize,
    #[serde(default)]
    tex_coord: usize,
    scale: Option<f32>,
    #[serde(default)]
    extensions: MapExtensions,
}

#[derive(Default, Deserialize)]
struct MapExtensions {
    #[serde(rename = "KHR_texture_transform")]
    transform: Option<UvTransform>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct UvTransform {
    tex_coord: Option<usize>,
    offset: Option<[f32; 2]>,
    rotation: Option<f32>,
    scale: Option<[f32; 2]>,
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct Pbr {
    base_color_factor: Option<[f32; 4]>,
    metallic_factor: Option<f32>,
    roughness_factor: Option<f32>,
    base_color_texture: Option<Map>,
    metallic_roughness_texture: Option<Map>,
}

#[derive(Default, Deserialize)]
struct Extensions {
    #[serde(rename = "KHR_materials_unlit")]
    unlit: Option<serde::de::IgnoredAny>,
    #[serde(rename = "KHR_materials_emissive_strength")]
    strength: Option<Strength>,
}

#[derive(Deserialize)]
struct Strength {
    #[serde(rename = "emissiveStrength")]
    value: Option<f32>,
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub(super) struct Description {
    name: String,
    pbr_metallic_roughness: Pbr,
    double_sided: bool,
    alpha_mode: Option<String>,
    alpha_cutoff: Option<f32>,
    emissive_factor: [f32; 3],
    normal_texture: Option<Map>,
    emissive_texture: Option<Map>,
    occlusion_texture: Option<serde::de::IgnoredAny>,
    extensions: Extensions,
}

impl Importer<'_> {
    pub(super) fn material(&mut self, index: Option<usize>) -> Result<usize> {
        if let Some(&id) = self.materials.get(&index) {
            return Ok(id);
        }
        let default = Description::default();
        let desc = match index {
            Some(i) => self
                .doc
                .materials
                .get(i)
                .context("invalid material index")?,
            None => &default,
        };
        let pbr = &desc.pbr_metallic_roughness;
        let strength = desc
            .extensions
            .strength
            .as_ref()
            .and_then(|s| s.value)
            .unwrap_or(1.);
        let emissive = desc.emissive_factor.map(|v| v * strength);
        ensure!(
            emissive.iter().all(|n| n.is_finite() && *n >= 0.),
            "invalid emissive factor"
        );
        let (alpha_cutoff, blend) = match desc.alpha_mode.as_deref().unwrap_or("OPAQUE") {
            "OPAQUE" => (0., false),
            "MASK" => (desc.alpha_cutoff.unwrap_or(0.5), false),
            "BLEND" => (0., true),
            _ => bail!("invalid material alpha mode"),
        };
        if desc.occlusion_texture.is_some() {
            self.warn("Occlusion maps are ignored");
        }
        let material = Material {
            name: desc.name.clone(),
            base_color: pbr.base_color_factor.unwrap_or([1.; 4]),
            metallic: pbr.metallic_factor.unwrap_or(1.),
            roughness: pbr.roughness_factor.unwrap_or(1.),
            emissive,
            base_map: self.map(pbr.base_color_texture.as_ref())?,
            normal_map: self.map(desc.normal_texture.as_ref())?,
            mr_map: self.map(pbr.metallic_roughness_texture.as_ref())?,
            emissive_map: self.map(desc.emissive_texture.as_ref())?,
            normal_scale: desc
                .normal_texture
                .as_ref()
                .and_then(|m| m.scale)
                .unwrap_or(1.),
            alpha_cutoff,
            blend,
            double_sided: desc.double_sided,
            unlit: desc.extensions.unlit.is_some(),
        };
        let id = self.scene.materials.len();
        self.scene.materials.push(material);
        self.materials.insert(index, id);
        Ok(id)
    }

    fn map(&mut self, map: Option<&Map>) -> Result<Option<TextureRef>> {
        let Some(map) = map else { return Ok(None) };
        let tr = map.extensions.transform.as_ref();
        let uv = tr.and_then(|t| t.tex_coord).unwrap_or(map.tex_coord);
        ensure!(uv == 0, "only TEXCOORD_0 is supported");
        let src = self
            .doc
            .textures
            .get(map.index)
            .context("invalid texture index")?;
        let image = src
            .extensions
            .webp
            .as_ref()
            .map(|webp| webp.source)
            .or(src.source)
            .context("texture has no supported source")?;

        // The same image can have many independent UV transforms and color usages.
        let texture = if let Some(&id) = self.images.get(&image) {
            id
        } else {
            let pixels = self
                .decode(image)
                .with_context(|| format!("image {image}"))?;
            let id = self.scene.textures.len();
            self.scene.textures.push(pixels);
            self.images.insert(image, id);
            id
        };
        Ok(Some(TextureRef {
            texture,
            offset: tr.and_then(|t| t.offset).unwrap_or_default(),
            scale: tr.and_then(|t| t.scale).unwrap_or([1.; 2]),
            rotation: tr.and_then(|t| t.rotation).unwrap_or_default(),
        }))
    }

    fn decode(&mut self, index: usize) -> Result<Texture> {
        let image = self.doc.images.get(index).context("invalid image index")?;
        let format = match image.mime_type.as_str() {
            "image/png" => ImageFormat::Png,
            "image/jpeg" => ImageFormat::Jpeg,
            "image/webp" => ImageFormat::WebP,
            _ => bail!("unsupported embedded image format"),
        };
        ensure!(
            self.scene.textures.len() < 512,
            "too many resident textures"
        );
        let data = self.data.image(image.buffer_view)?;
        ensure!(data.len() <= 64 << 20, "image payload exceeds 64 MiB");
        self.encoded_bytes_left = self
            .encoded_bytes_left
            .checked_sub(data.len())
            .context("encoded image budget exceeded")?;
        let mut reader = ImageReader::with_format(Cursor::new(data), format);
        let mut limits = Limits::default();
        limits.max_image_width = Some(4096);
        limits.max_image_height = Some(4096);
        limits.max_alloc = Some(128 << 20);
        reader.limits(limits);
        let decoder = reader.into_decoder()?;
        ensure!(
            decoder.total_bytes() <= 128 << 20,
            "decoded image exceeds 128 MiB"
        );
        let (w, h) = decoder.dimensions();
        ensure!(w > 0 && h > 0, "empty image");
        self.pixel_budget = self
            .pixel_budget
            .checked_sub(u64::from(w) * u64::from(h))
            .context("decoded image budget exceeded")?;
        let mut pixels = DynamicImage::from_decoder(decoder)?;
        if w.max(h) > self.edge {
            self.warn("Large textures were downsampled to the configured size limit");
            pixels = pixels.thumbnail(self.edge, self.edge);
        }
        let rgba = pixels.into_rgba8();
        self.held_bytes = self
            .held_bytes
            .checked_sub(rgba.len())
            .context("texture memory budget exceeded")?;
        Ok(Texture {
            width: rgba.width(),
            height: rgba.height(),
            rgba: rgba.into_raw(),
        })
    }
}
