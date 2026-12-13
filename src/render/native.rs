use super::{Camera, Renderer, request_device};
use crate::{Armillary, Scene};
use anyhow::{Result, ensure};
use image::ImageEncoder;
use std::{fs, path::Path};

/// Render one frame into a new PNG file. For a live loop retain a [Renderer].
///
/// # Errors
/// Returns an error on invalid inputs, unavailable device, readback or I/O failure.
pub fn save_png(scene: Scene, camera: Camera, size: [u32; 2], path: &Path) -> Result<()> {
    save_frame(scene, None, camera, size, 0., path)
}

/// Render the built-in animation at the supplied time when present.
///
/// # Errors
/// See [`save_png`].
pub fn save_frame(
    scene: Scene,
    animation: Option<Armillary>,
    camera: Camera,
    [width, height]: [u32; 2],
    time: f32,
    output: &Path,
) -> Result<()> {
    ensure!(
        time.is_finite()
            && camera.light < 4
            && [camera.pitch, camera.yaw, camera.distance]
                .into_iter()
                .all(f32::is_finite),
        "invalid time, camera or lighting"
    );
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
    println!(
        "{} ({:?})",
        adapter.get_info().name,
        adapter.get_info().backend
    );
    let (device, queue) = pollster::block_on(request_device(&adapter))?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = Renderer::new(device, queue, format, [width, height], scene)?;
    if let Some(anim) = animation {
        renderer.animation(anim);
    }
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let out = renderer.device().create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    renderer.render(
        &out.create_view(&wgpu::TextureViewDescriptor::default()),
        camera,
        time,
    );
    let stride = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buf = renderer.device().create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(stride) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = renderer
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
        out.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        size,
    );
    renderer.queue().submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    renderer
        .device()
        .poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()??;
    let pixels = buf.slice(..).get_mapped_range()?;
    let mut packed = Vec::with_capacity((width * height * 4) as usize);
    for row in pixels.chunks_exact(stride as usize) {
        packed.extend_from_slice(&row[..width as usize * 4]);
    }

    let file = fs::File::create_new(output)?;
    image::codecs::png::PngEncoder::new(file).write_image(
        &packed,
        width,
        height,
        image::ExtendedColorType::Rgba8,
    )?;
    println!("{} color draws · {}", renderer.draws(), output.display());
    Ok(())
}
