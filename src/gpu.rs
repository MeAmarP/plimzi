//! Synchronous RGB8 and RGBA8 luma conversion via native wgpu compute.
//! Reuse a device across calls. Every conversion returns to host memory.
use crate::core::{Image, ImageView, PixelFormat};
use crate::imgproc::backend::{BackendError, GrayscaleBackend, Transfer};
use wgpu::{BufferUsages as Usage, ComputePipeline, Device, Queue};

/// One hardware adapter and two compiled kernels. Software adapters are excluded.
pub struct Gpu {
    device: Device,
    queue: Queue,
    name: String,
    pipelines: [ComputePipeline; 2],
}

fn failure(e: impl std::fmt::Display) -> BackendError {
    BackendError::Device(e.to_string())
}

fn adapters() -> impl Iterator<Item = (String, wgpu::Adapter)> {
    wgpu::Instance::default()
        .enumerate_adapters(wgpu::Backends::VULKAN | wgpu::Backends::DX12)
        .into_iter()
        .filter_map(|a| {
            let info = a.get_info();
            matches!(
                info.device_type,
                wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
            )
            .then(|| (format!("{} ({:?})", info.name, info.backend), a))
        })
}

impl Gpu {
    /// Names accepted by [Self::open]. Enumeration can change between calls.
    pub fn devices() -> Vec<String> {
        adapters().map(|a| a.0).collect()
    }

    /// Open the first hardware adapter with this exact name and graphics API.
    pub fn open(name: &str) -> Result<Self, BackendError> {
        let (name, adapter) = adapters()
            .find(|a| a.0 == name)
            .ok_or(BackendError::Unsupported)?;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).map_err(failure)?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::include_wgsl!("luma.wgsl"));
        let pipelines = ["rgb", "rgba"].map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            return Err(failure(error));
        }
        Ok(Self {
            device,
            queue,
            name,
            pipelines,
        })
    }
}

impl GrayscaleBackend for Gpu {
    fn device(&self) -> &str {
        &self.name
    }
    fn transfer(&self, input: ImageView<'_>) -> Option<Transfer> {
        if input.format() == PixelFormat::Gray8 {
            return None;
        }
        let limits = self.device.limits();
        let pixels = input.width().checked_mul(input.height())?;
        let download_bytes = pixels.checked_next_multiple_of(4)?;
        let upload_bytes = download_bytes.checked_mul(input.format().channels())?;
        (upload_bytes <= limits.max_storage_buffer_binding_size as usize
            && upload_bytes as u64 <= limits.max_buffer_size
            && download_bytes.div_ceil(512) <= limits.max_compute_workgroups_per_dimension as usize)
            .then_some(Transfer::Copy {
                upload_bytes,
                download_bytes,
            })
    }
    fn convert(&self, input: ImageView<'_>) -> Result<Image, BackendError> {
        let Some(Transfer::Copy {
            upload_bytes,
            download_bytes,
        }) = self.transfer(input)
        else {
            return Err(BackendError::Unsupported);
        };
        let channels = input.format().channels();
        let pipeline = &self.pipelines[channels - 3];
        let mut out = Image::zeros(input.width(), input.height(), PixelFormat::Gray8)?;
        let buffer = |size: usize, usage, mapped_at_creation| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: size as u64,
                usage,
                mapped_at_creation,
            })
        };
        let src = buffer(upload_bytes, Usage::STORAGE, true);
        {
            let mut mapped = src.slice(..).get_mapped_range_mut();
            for y in 0..input.height() {
                let row = input.row(y).unwrap();
                mapped[y * row.len()..(y + 1) * row.len()].copy_from_slice(row);
            }
        }
        src.unmap();
        let dst = buffer(download_bytes, Usage::STORAGE | Usage::COPY_SRC, false);
        let read = buffer(download_bytes, Usage::COPY_DST | Usage::MAP_READ, false);
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dst.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(download_bytes.div_ceil(512) as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&dst, 0, &read, 0, download_bytes as u64);
        self.queue.submit([encoder.finish()]);
        let slice = read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device.poll(wgpu::PollType::Wait).map_err(failure)?;
        rx.recv().map_err(failure)?.map_err(failure)?;
        out.as_bytes_mut()
            .copy_from_slice(&slice.get_mapped_range()[..input.width() * input.height()]);
        read.unmap();
        Ok(out)
    }
}

#[test]
#[ignore = "requires a native compute GPU"]
fn hardware_luma_matches_scalar() {
    assert!(check_devices() > 0, "no native compute GPU available");
}

/// For hosted runners that may expose only software devices. Keep the
/// mandatory release test separate so a missing adapter cannot satisfy it.
#[test]
#[ignore = "probe native adapters on hosted runners"]
fn probe_native_gpu() {
    if check_devices() == 0 {
        println!("No hardware adapter exposed. Skipping hardware validation.");
    }
}

#[cfg(test)]
fn check_devices() -> usize {
    let devices = Gpu::devices();
    for name in &devices {
        let gpu = Gpu::open(name).unwrap();
        for format in [PixelFormat::Rgb8, PixelFormat::Rgba8] {
            for w in [1, 2, 3, 4, 19, 513] {
                let stride = w * format.channels() + 5;
                let pixels: Vec<_> = (0..stride * 3).map(|k| (k * 39 + k / 5) as u8).collect();
                let view = ImageView::from_bytes(w, 3, format, stride, &pixels).unwrap();
                assert_eq!(
                    gpu.convert(view).unwrap(),
                    crate::imgproc::grayscale(view).unwrap()
                );
            }
        }
        let gray = Image::zeros(1, 1, PixelFormat::Gray8).unwrap();
        assert!(matches!(
            gpu.convert(gray.view()),
            Err(BackendError::Unsupported)
        ));
        println!("Validated GPU luma on {name}");
    }
    devices.len()
}
