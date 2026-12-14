//! Worker-side GLB/VRM/Meshopt/VRMA + Basis Universal KTX2 decoder WASM (`web/pkg-assets`).
//!
//! Runs 100% off the main thread in Web Workers: parses glTF 2.0 / VRM 0.x & 1.0, decompresses
//! `EXT_meshopt_compression`, transcodes embedded `KHR_texture_basisu` Zstd UASTC / `BasisLZ` ETC1S
//! textures to the host GPU's native block format (`BC7`/`BC1`/`BC3`/`ETC2`/`RGBA8`), and returns
//! a flat zero-copy `KMDL` (`Uint8Array`) ready to transfer to main-thread `web/pkg-core`.

use js_sys::{Array, Object, Reflect, Uint8Array};
use wasm_bindgen::prelude::*;

#[inline(never)]
#[allow(clippy::needless_pass_by_value)]
fn err_js(err: anyhow::Error) -> JsValue {
    JsValue::from_str(&format!("{err:#}"))
}

/// Transcode one standalone Basis Universal KTX2 (`Zstd UASTC` or `BasisLZ ETC1S`) buffer
/// into a packed `KTXP` binary payload for `Viewer.uploadPretranscodedKtx2`.
#[wasm_bindgen(js_name = transcodeKtx2)]
pub fn transcode_ktx2(bytes: &[u8], target_format: &str) -> Result<Uint8Array, JsValue> {
    let packed = crate::ktx2::transcode_ktx2_packed(bytes, target_format).map_err(err_js)?;
    Ok(Uint8Array::from(packed.as_slice()))
}

/// Parse one GLB/VRM asset off-main-thread, transcoding ALL embedded Basis Universal KTX2
/// textures to `ktx2_target` (`"bc7"`, `"etc2"`, `"bc1"`, `"rgba8"`) and marking PNG/JPEG/WebP
/// images as bitmap slots for parallel native `createImageBitmap` decoding.
/// Returns a transferable `KMDL` `Uint8Array` ready for `World.addPacked` / `Viewer.attachPackedOutfit`.
#[wasm_bindgen(js_name = parseGlbToPacked)]
pub fn parse_glb_to_packed(
    bytes: &[u8],
    rigged: bool,
    ktx2_target: &str,
) -> Result<Uint8Array, JsValue> {
    let skip_ktx2 = ktx2_target.eq_ignore_ascii_case("skip");
    // 1) Transcode embedded KTX2 images unless caller requested `"skip"` (parallel worker splice).
    let ktx2_slices = crate::glb::extract_glb_ktx2_slices(bytes).map_err(err_js)?;
    let mut pretranscoded = Vec::with_capacity(if skip_ktx2 { 0 } else { ktx2_slices.len() });
    if !skip_ktx2 {
        for slice in &ktx2_slices {
            if let Some((offset, len)) = *slice {
                let packed =
                    crate::ktx2::transcode_ktx2_packed(&bytes[offset..offset + len], ktx2_target)
                        .map_err(err_js)?;
                let ct = crate::ktx2::unpack_pretranscoded_ktx2(&packed).map_err(err_js)?;
                pretranscoded.push(Some(ct));
            } else {
                pretranscoded.push(None);
            }
        }
    }

    // 2) Mark embedded PNG/JPEG/WebP images (and skipped KTX2 images when `skip_ktx2`) as 1x1
    //    placeholders so main thread splices native `ImageBitmap` / worker-transcoded `KTXP`.
    let img_slices = crate::glb::extract_glb_image_slices(bytes).map_err(err_js)?;
    let total_imgs = img_slices.len().max(ktx2_slices.len());
    let placeholders: Vec<Option<crate::Texture>> = (0..total_imgs)
        .map(|i| {
            let is_img = img_slices.get(i).is_some_and(Option::is_some);
            let is_skip_ktx = skip_ktx2 && ktx2_slices.get(i).is_some_and(Option::is_some);
            (is_img || is_skip_ktx).then(|| crate::Texture {
                width: 1,
                height: 1,
                rgba: vec![255, 255, 255, 255],
            })
        })
        .collect();

    // 3) Parse glTF / VRM / Meshopt / morphs / skinning and encode to flat `KMDL`.
    let packed = if rigged {
        let (scene, rig, sources) =
            crate::glb::rigged_glb_with_predecoded_mapped(bytes, pretranscoded, placeholders)
                .map_err(err_js)?;
        crate::bin_codec::encode_packed_model(&scene, Some(&rig), &sources)
    } else {
        let (scene, sources) =
            crate::glb::from_glb_with_predecoded_mapped(bytes, pretranscoded, placeholders)
                .map_err(err_js)?;
        crate::bin_codec::encode_packed_model(&scene, None, &sources)
    };
    Ok(Uint8Array::from(packed.as_slice()))
}

/// Parse a `.vrma` (`VRMC_vrm_animation`) GLB buffer off-main-thread into a `KVRM` `Uint8Array`
/// ready for `Viewer.loadPackedVrma`.
#[wasm_bindgen(js_name = parseVrmaToPacked)]
pub fn parse_vrma_to_packed(
    bytes: &[u8],
    clip_index: u32,
    looping: bool,
) -> Result<Uint8Array, JsValue> {
    let vrma = crate::VrmaClip::from_glb(bytes, clip_index as usize, looping).map_err(err_js)?;
    let packed = crate::bin_codec::encode_packed_vrma(&vrma);
    Ok(Uint8Array::from(packed.as_slice()))
}

/// Extract embedded PNG/JPEG/WebP image byte ranges and MIME types from a GLB for parallel
/// native `createImageBitmap` decoding.
#[wasm_bindgen(js_name = extractGlbImages)]
pub fn extract_glb_images(bytes: &[u8]) -> Result<Array, JsValue> {
    let slices = crate::glb::extract_glb_image_slices(bytes).map_err(err_js)?;
    let out = Array::new();
    for slot in slices {
        match slot {
            Some((offset, len, mime)) => {
                let obj = Object::new();
                let start_u32 = u32::try_from(offset).unwrap_or(u32::MAX);
                let end_u32 = u32::try_from(offset + len).unwrap_or(u32::MAX);
                let _ = Reflect::set(
                    &obj,
                    &JsValue::from_str("start"),
                    &JsValue::from_f64(f64::from(start_u32)),
                );
                let _ = Reflect::set(
                    &obj,
                    &JsValue::from_str("end"),
                    &JsValue::from_f64(f64::from(end_u32)),
                );
                let _ = Reflect::set(&obj, &JsValue::from_str("mime"), &JsValue::from_str(&mime));
                out.push(&obj);
            }
            None => {
                out.push(&JsValue::NULL);
            }
        }
    }
    Ok(out)
}

/// Parse one GLB/VRM asset off-main-thread using KTX2 textures that were ALREADY transcoded
/// in parallel across multiple worker threads (`pretranscoded`: array aligned to glTF images,
/// with `Uint8Array` `KTXP` payloads or `null`). Returns a transferable `KMDL` `Uint8Array`.
#[wasm_bindgen(js_name = parseGlbWithPretranscoded)]
pub fn parse_glb_with_pretranscoded(
    bytes: &[u8],
    rigged: bool,
    pretranscoded_js: &Array,
) -> Result<Uint8Array, JsValue> {
    let len = pretranscoded_js.length();
    let mut pretranscoded = Vec::with_capacity(len as usize);
    for i in 0..len {
        let entry = pretranscoded_js.get(i);
        if entry.is_null() || entry.is_undefined() {
            pretranscoded.push(None);
        } else {
            let u8a = entry
                .dyn_into::<Uint8Array>()
                .map_err(|_| JsValue::from_str("expected Uint8Array or null in pretranscoded"))?;
            let ct = crate::ktx2::unpack_pretranscoded_ktx2(&u8a.to_vec()).map_err(err_js)?;
            pretranscoded.push(Some(ct));
        }
    }
    let img_slices = crate::glb::extract_glb_image_slices(bytes).map_err(err_js)?;
    let placeholders: Vec<Option<crate::Texture>> = img_slices
        .iter()
        .map(|slot| {
            slot.as_ref().map(|_| crate::Texture {
                width: 1,
                height: 1,
                rgba: vec![255, 255, 255, 255],
            })
        })
        .collect();
    let packed = if rigged {
        let (scene, rig, sources) =
            crate::glb::rigged_glb_with_predecoded_mapped(bytes, pretranscoded, placeholders)
                .map_err(err_js)?;
        crate::bin_codec::encode_packed_model(&scene, Some(&rig), &sources)
    } else {
        let (scene, sources) =
            crate::glb::from_glb_with_predecoded_mapped(bytes, pretranscoded, placeholders)
                .map_err(err_js)?;
        crate::bin_codec::encode_packed_model(&scene, None, &sources)
    };
    Ok(Uint8Array::from(packed.as_slice()))
}

/// Extract embedded KTX2 image byte slices from a GLB (for custom worker pipelines).
#[wasm_bindgen(js_name = extractGlbKtx2)]
pub fn extract_glb_ktx2(bytes: &[u8]) -> Result<Array, JsValue> {
    let slices = crate::glb::extract_glb_ktx2_slices(bytes).map_err(err_js)?;
    let out = Array::new();
    for slot in slices {
        match slot {
            Some((offset, len)) => {
                out.push(&Uint8Array::from(&bytes[offset..offset + len]));
            }
            None => {
                out.push(&JsValue::NULL);
            }
        }
    }
    Ok(out)
}
