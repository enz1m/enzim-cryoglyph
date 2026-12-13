// Modified by enzUI contributors. See FORK.md.
use crate::{Cache, CacheKey, GlyphDetails, text_render::ContentType};
use etagere::{AllocId, Allocation, BucketedAtlasAllocator, size2};
use lru::LruCache;
use rustc_hash::FxHasher;
use std::hash::BuildHasherDefault;
use wgpu::{
    BindGroup, CommandEncoderDescriptor, DepthStencilState, Device, Extent3d, MultisampleState,
    Origin3d, Queue, RenderPipeline, TexelCopyTextureInfo, Texture, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    TextureViewDescriptor,
};

type Hasher = BuildHasherDefault<FxHasher>;

// Eviction stops at the current generation and skips entries with no allocation.
pub(crate) fn evict_least_recently_used_entry(
    glyph_cache: &mut LruCache<CacheKey, GlyphDetails, Hasher>,
    generation: usize,
) -> Option<(AllocId, u64)> {
    let (_, mut value) = glyph_cache.peek_lru()?;

    while value.atlas_id.is_none() {
        if value.last_used == generation {
            return None;
        }

        let _ = glyph_cache.pop_lru();

        (_, value) = glyph_cache.peek_lru()?;
    }

    if value.last_used == generation {
        return None;
    }

    let (_, value) = glyph_cache.pop_lru().unwrap();
    let texels = u64::from(value.width) * u64::from(value.height);

    Some((value.atlas_id.unwrap(), texels))
}

#[cfg(test)]
pub(crate) fn evict_least_recently_used(
    glyph_cache: &mut LruCache<CacheKey, GlyphDetails, Hasher>,
    generation: usize,
) -> Option<AllocId> {
    evict_least_recently_used_entry(glyph_cache, generation).map(|(id, _)| id)
}

/// Cumulative activity counters and current texture sizes for a [`TextAtlas`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AtlasStatistics {
    /// Glyphs rasterized (`SwashCache::get_image_uncached`) while preparing
    /// text. Only glyphs that were not already in the atlas are counted.
    pub glyphs_rasterized: u64,
    /// Rasterized glyphs with empty bitmaps that require no upload.
    pub glyphs_without_pixels: u64,
    /// Re-rasterizations during growth, which preserves glyphs through GPU copies.
    pub glyphs_rerasterized_on_growth: u64,
    /// `Queue::write_texture` calls made to upload glyph bitmaps.
    pub glyph_queue_writes: u64,
    /// Bytes uploaded through `Queue::write_texture` for glyph bitmaps.
    pub glyph_queue_write_bytes: u64,
    /// Successful atlas growths (one per atlas kind).
    pub growths: u64,
    /// Successful atlas shrinks (one per atlas kind).
    pub shrinks: u64,
    /// Stale glyphs evicted during [`TextAtlas::trim`].
    pub glyphs_evicted: u64,
    /// Growth attempts refused because the atlas is already at the adapter's
    /// `max_texture_dimension_2d`. A non-zero value means text may be dropped.
    pub growth_failures: u64,
    /// GPU texture-to-texture copies performed to preserve grown or shrunk atlases.
    pub texture_copies: u64,
    /// Bytes preserved by GPU texture-to-texture copies during growth or shrink.
    pub texture_copy_bytes: u64,
    /// Current side length of the mask (monochrome) atlas, in texels.
    pub mask_size: u32,
    /// Current side length of the color atlas, in texels.
    pub color_size: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct InnerStatistics {
    pub glyphs_rasterized: u64,
    pub glyphs_without_pixels: u64,
    pub glyphs_rerasterized_on_growth: u64,
    pub glyph_queue_writes: u64,
    pub glyph_queue_write_bytes: u64,
    pub growths: u64,
    pub shrinks: u64,
    pub glyphs_evicted: u64,
    pub growth_failures: u64,
    pub texture_copies: u64,
    pub texture_copy_bytes: u64,
}

#[allow(dead_code)]
pub(crate) struct InnerAtlas {
    pub kind: Kind,
    pub device: Device,
    pub queue: Queue,
    pub texture: Texture,
    pub texture_view: TextureView,
    pub packer: BucketedAtlasAllocator,
    pub size: u32,
    pub glyph_cache: LruCache<CacheKey, GlyphDetails, Hasher>,
    /// Total area (in texels) of sized glyphs currently resident in `glyph_cache`.
    pub allocated_texels: u64,
    /// Consecutive `trim()` calls during which this atlas was underutilized
    /// enough to shrink to a smaller power-of-two texture.
    pub underutilized_trims: u32,
    // A matching last-used generation protects a glyph until the next trim.
    pub generation: usize,
    pub max_texture_dimension_2d: u32,
    /// The adapter's hard limit; `max_texture_dimension_2d` is the effective
    /// cap and may be lowered below it as a VRAM budget.
    pub adapter_max_texture_dimension_2d: u32,
    pub stats: InnerStatistics,
}

impl InnerAtlas {
    const INITIAL_SIZE: u32 = 256;
    // Trims count drawn frames across all windows sharing the atlas.
    pub(crate) const STALE_GRACE_TRIMS: usize = 240;
    /// Smallest atlas side that evicts stale glyphs. Below it a shrink saves
    /// too little memory to justify rasterizing evicted glyphs again.
    pub(crate) const EVICTION_MIN_SIZE: u32 = 1024;
    /// Consecutive underutilized `trim()` cycles required before shrinking,
    /// preventing grow/shrink thrashing across transient dips.
    pub(crate) const SHRINK_HYSTERESIS_TRIMS: u32 = 8;
    /// Required area headroom after shrinking (post-shrink occupancy <= 25%).
    const SHRINK_HEADROOM_FACTOR: u64 = 4;

    fn new(device: &Device, queue: &Queue, kind: Kind) -> Self {
        let max_texture_dimension_2d = device.limits().max_texture_dimension_2d;
        let size = Self::INITIAL_SIZE.min(max_texture_dimension_2d);

        let packer = BucketedAtlasAllocator::new(size2(size as i32, size as i32));

        // Create a texture to use for our atlas
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("glyphon atlas"),
            size: Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: kind.texture_format(),
            // COPY_SRC so growth and shrink can blit cached glyphs on the GPU
            // instead of rasterizing them again.
            usage: TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_DST
                | TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        let texture_view = texture.create_view(&TextureViewDescriptor::default());

        let glyph_cache = LruCache::unbounded_with_hasher(Hasher::default());

        Self {
            kind,
            device: device.clone(),
            queue: queue.clone(),
            texture,
            texture_view,
            packer,
            size,
            glyph_cache,
            allocated_texels: 0,
            underutilized_trims: 0,
            generation: 0,
            max_texture_dimension_2d,
            adapter_max_texture_dimension_2d: max_texture_dimension_2d,
            stats: InnerStatistics::default(),
        }
    }

    pub(crate) fn try_allocate(&mut self, width: usize, height: usize) -> Option<Allocation> {
        let size = size2(width as i32, height as i32);

        loop {
            let allocation = self.packer.allocate(size);

            if allocation.is_some() {
                return allocation;
            }

            // Try to free least recently used allocation
            let (freed, freed_texels) =
                evict_least_recently_used_entry(&mut self.glyph_cache, self.generation)?;

            self.packer.deallocate(freed);
            self.allocated_texels = self.allocated_texels.saturating_sub(freed_texels);
        }
    }

    // The adapter limit and existing allocation bound the requested cap.
    pub(crate) fn set_max_size(&mut self, max_size: u32) {
        self.max_texture_dimension_2d = max_size
            .min(self.adapter_max_texture_dimension_2d)
            .max(self.size);
    }

    pub fn num_channels(&self) -> usize {
        self.kind.num_channels()
    }

    // The packer preserves existing glyph coordinates during growth.
    pub(crate) fn grow(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        if self.size >= self.max_texture_dimension_2d {
            self.stats.growth_failures += 1;
            return false;
        }

        // Grow each dimension by a factor of 2. The growth factor was chosen to match the growth
        // factor of `Vec`.`
        const GROWTH_FACTOR: u32 = 2;
        let new_size = (self.size * GROWTH_FACTOR).min(self.max_texture_dimension_2d);

        self.packer.grow(size2(new_size as i32, new_size as i32));

        // Create a texture to use for our atlas
        let new_texture = device.create_texture(&TextureDescriptor {
            label: Some("glyphon atlas"),
            size: Extent3d {
                width: new_size,
                height: new_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: self.kind.texture_format(),
            usage: TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_DST
                | TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        let old_texture = std::mem::replace(&mut self.texture, new_texture);
        let old_size = self.size;

        // Pending queue writes are flushed before the copy in the next submission.
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("cryoglyph atlas growth copy"),
        });

        encoder.copy_texture_to_texture(
            TexelCopyTextureInfo {
                texture: &old_texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            Extent3d {
                width: old_size,
                height: old_size,
                depth_or_array_layers: 1,
            },
        );

        queue.submit(Some(encoder.finish()));

        self.stats.growths += 1;
        self.stats.texture_copies += 1;
        self.stats.texture_copy_bytes +=
            u64::from(old_size) * u64::from(old_size) * self.kind.num_channels() as u64;

        self.texture_view = self.texture.create_view(&TextureViewDescriptor::default());
        self.size = new_size;
        self.underutilized_trims = 0;

        true
    }

    /// Evicts glyphs that have not been referenced for at least
    /// [`Self::STALE_GRACE_TRIMS`] trim cycles, freeing their packer slots.
    fn evict_stale(&mut self) -> u64 {
        let mut evicted_count = 0u64;

        while let Some((_, value)) = self.glyph_cache.peek_lru() {
            if self.generation.wrapping_sub(value.last_used) < Self::STALE_GRACE_TRIMS {
                break;
            }

            let (_, evicted) = self.glyph_cache.pop_lru().unwrap();
            if let Some(alloc_id) = evicted.atlas_id {
                self.packer.deallocate(alloc_id);
                self.allocated_texels = self
                    .allocated_texels
                    .saturating_sub(u64::from(evicted.width) * u64::from(evicted.height));
            }
            evicted_count += 1;
        }

        self.stats.glyphs_evicted += evicted_count;
        evicted_count
    }

    /// Returns the smallest power-of-two texture side length strictly smaller
    /// than `self.size` that can comfortably hold all currently resident glyphs
    /// (at <= 25% occupancy and >= largest glyph side), or `None` if shrinking
    /// is not warranted.
    fn target_shrink_size(&self) -> Option<u32> {
        let min_side = Self::INITIAL_SIZE.min(self.max_texture_dimension_2d);
        if self.size <= min_side {
            return None;
        }

        let half = self.size / 2;
        if half < min_side {
            return None;
        }

        let required_area = self
            .allocated_texels
            .saturating_mul(Self::SHRINK_HEADROOM_FACTOR);
        if required_area > u64::from(half) * u64::from(half) {
            return None;
        }

        let mut max_glyph_side = 0u32;
        for (_, details) in self.glyph_cache.iter() {
            if details.atlas_id.is_some() {
                max_glyph_side = max_glyph_side
                    .max(u32::from(details.width))
                    .max(u32::from(details.height));
            }
        }

        let mut target = min_side;
        while target < self.size
            && (u64::from(target) * u64::from(target) < required_area || target < max_glyph_side)
        {
            target = target.saturating_mul(2);
        }

        if target < self.size {
            Some(target)
        } else {
            None
        }
    }

    // Repack live glyphs at a smaller power of two, starting at `target_size`.
    fn shrink_to(&mut self, mut target_size: u32) -> bool {
        let mut live: Vec<(CacheKey, u16, u16, u16, u16, ContentType)> = self
            .glyph_cache
            .iter()
            .filter_map(
                |(key, details)| match (details.atlas_id, &details.gpu_cache) {
                    (Some(_), &crate::GpuCacheStatus::InAtlas { x, y, content_type }) => {
                        Some((*key, x, y, details.width, details.height, content_type))
                    }
                    _ => None,
                },
            )
            .collect();

        // Pack taller glyphs first for tighter shelf/bucket packing.
        live.sort_unstable_by(|a, b| b.4.cmp(&a.4).then_with(|| b.3.cmp(&a.3)));

        let (final_size, new_packer, placements) = loop {
            if target_size >= self.size {
                return false;
            }

            let mut packer =
                BucketedAtlasAllocator::new(size2(target_size as i32, target_size as i32));
            let mut placed = Vec::with_capacity(live.len());
            let mut ok = true;

            for &(key, old_x, old_y, width, height, content_type) in &live {
                if let Some(alloc) = packer.allocate(size2(i32::from(width), i32::from(height))) {
                    placed.push((key, old_x, old_y, width, height, content_type, alloc));
                } else {
                    ok = false;
                    break;
                }
            }

            if ok {
                break (target_size, packer, placed);
            }

            target_size = target_size.saturating_mul(2);
        };

        let new_texture = self.device.create_texture(&TextureDescriptor {
            label: Some("glyphon atlas"),
            size: Extent3d {
                width: final_size,
                height: final_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: self.kind.texture_format(),
            usage: TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_DST
                | TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        let old_texture = std::mem::replace(&mut self.texture, new_texture);

        if !placements.is_empty() {
            let mut encoder = self
                .device
                .create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("cryoglyph atlas shrink copy"),
                });
            let channels = self.kind.num_channels() as u64;
            let mut copied_bytes = 0u64;

            for (key, old_x, old_y, width, height, content_type, alloc) in placements {
                let new_x = alloc.rectangle.min.x as u16;
                let new_y = alloc.rectangle.min.y as u16;

                encoder.copy_texture_to_texture(
                    TexelCopyTextureInfo {
                        texture: &old_texture,
                        mip_level: 0,
                        origin: Origin3d {
                            x: u32::from(old_x),
                            y: u32::from(old_y),
                            z: 0,
                        },
                        aspect: TextureAspect::All,
                    },
                    TexelCopyTextureInfo {
                        texture: &self.texture,
                        mip_level: 0,
                        origin: Origin3d {
                            x: u32::from(new_x),
                            y: u32::from(new_y),
                            z: 0,
                        },
                        aspect: TextureAspect::All,
                    },
                    Extent3d {
                        width: u32::from(width),
                        height: u32::from(height),
                        depth_or_array_layers: 1,
                    },
                );

                if let Some(details) = self.glyph_cache.peek_mut(&key) {
                    details.atlas_id = Some(alloc.id);
                    details.gpu_cache = crate::GpuCacheStatus::InAtlas {
                        x: new_x,
                        y: new_y,
                        content_type,
                    };
                }

                copied_bytes += u64::from(width) * u64::from(height) * channels;
            }

            self.queue.submit(Some(encoder.finish()));
            self.stats.texture_copies += live.len() as u64;
            self.stats.texture_copy_bytes += copied_bytes;
        }

        self.packer = new_packer;
        self.texture_view = self.texture.create_view(&TextureViewDescriptor::default());
        self.size = final_size;
        self.stats.shrinks += 1;
        self.underutilized_trims = 0;

        true
    }

    fn trim(&mut self) -> bool {
        if self.size >= Self::EVICTION_MIN_SIZE {
            self.evict_stale();
        }

        let half = u64::from(self.size / 2);
        let underutilized = self.size > Self::INITIAL_SIZE.min(self.max_texture_dimension_2d)
            && self
                .allocated_texels
                .saturating_mul(Self::SHRINK_HEADROOM_FACTOR)
                <= half * half;

        let shrank = if underutilized {
            self.underutilized_trims = self.underutilized_trims.saturating_add(1);
            if self.underutilized_trims >= Self::SHRINK_HYSTERESIS_TRIMS {
                // A refused repack waits for another full hysteresis period.
                self.underutilized_trims = 0;
                self.target_shrink_size()
                    .is_some_and(|target_size| self.shrink_to(target_size))
            } else {
                false
            }
        } else {
            self.underutilized_trims = 0;
            false
        };

        self.generation = self.generation.wrapping_add(1);
        shrank
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Mask,
    Color { srgb: bool },
}

impl Kind {
    fn num_channels(self) -> usize {
        match self {
            Kind::Mask => 1,
            Kind::Color { .. } => 4,
        }
    }

    fn texture_format(self) -> wgpu::TextureFormat {
        match self {
            Kind::Mask => TextureFormat::R8Unorm,
            Kind::Color { srgb } => {
                if srgb {
                    TextureFormat::Rgba8UnormSrgb
                } else {
                    TextureFormat::Rgba8Unorm
                }
            }
        }
    }
}

/// The color mode of an [`Atlas`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    /// Accurate color management.
    ///
    /// This mode will use a proper sRGB texture for colored glyphs. This will
    /// produce physically accurate color blending when rendering.
    Accurate,

    /// Web color management.
    ///
    /// This mode reproduces the color management strategy used in the Web and
    /// implemented by browsers.
    ///
    /// This entails storing glyphs colored using the sRGB color space in a
    /// linear RGB texture. Blending will not be physically accurate, but will
    /// produce the same results as most UI toolkits.
    ///
    /// This mode should be used to render to a linear RGB texture containing
    /// sRGB colors.
    Web,
}

/// An atlas containing a cache of rasterized glyphs that can be rendered.
pub struct TextAtlas {
    cache: Cache,
    device: Device,
    pub(crate) bind_group: BindGroup,
    pub(crate) color_atlas: InnerAtlas,
    pub(crate) mask_atlas: InnerAtlas,
    pub(crate) format: TextureFormat,
    pub(crate) color_mode: ColorMode,
}

impl TextAtlas {
    /// Creates a new [`TextAtlas`].
    pub fn new(device: &Device, queue: &Queue, cache: &Cache, format: TextureFormat) -> Self {
        Self::with_color_mode(device, queue, cache, format, ColorMode::Accurate)
    }

    /// Creates a new [`TextAtlas`] with the given [`ColorMode`].
    pub fn with_color_mode(
        device: &Device,
        queue: &Queue,
        cache: &Cache,
        format: TextureFormat,
        color_mode: ColorMode,
    ) -> Self {
        let color_atlas = InnerAtlas::new(
            device,
            queue,
            Kind::Color {
                srgb: match color_mode {
                    ColorMode::Accurate => true,
                    ColorMode::Web => false,
                },
            },
        );
        let mask_atlas = InnerAtlas::new(device, queue, Kind::Mask);

        let bind_group = cache.create_atlas_bind_group(
            device,
            &color_atlas.texture_view,
            &mask_atlas.texture_view,
        );

        Self {
            cache: cache.clone(),
            device: device.clone(),
            bind_group,
            color_atlas,
            mask_atlas,
            format,
            color_mode,
        }
    }

    /// Ends a frame. Glyphs unused for a while are evicted from large atlases,
    /// and an underused atlas moves its live glyphs into a smaller texture.
    /// After a shrink (see [`AtlasStatistics::shrinks`]) every prepared
    /// [`TextRenderer`](crate::TextRenderer) must prepare again before it
    /// renders, because its vertices hold the old glyph positions.
    pub fn trim(&mut self) {
        let mask_shrank = self.mask_atlas.trim();
        let color_shrank = self.color_atlas.trim();
        if mask_shrank || color_shrank {
            let device = self.device.clone();
            self.rebind(&device);
        }
    }

    /// Returns the [`AtlasStatistics`] accumulated since creation (or since the
    /// last [`TextAtlas::reset_statistics`]).
    pub fn statistics(&self) -> AtlasStatistics {
        let mask = &self.mask_atlas.stats;
        let color = &self.color_atlas.stats;

        AtlasStatistics {
            glyphs_rasterized: mask.glyphs_rasterized + color.glyphs_rasterized,
            glyphs_without_pixels: mask.glyphs_without_pixels + color.glyphs_without_pixels,
            glyphs_rerasterized_on_growth: mask.glyphs_rerasterized_on_growth
                + color.glyphs_rerasterized_on_growth,
            glyph_queue_writes: mask.glyph_queue_writes + color.glyph_queue_writes,
            glyph_queue_write_bytes: mask.glyph_queue_write_bytes + color.glyph_queue_write_bytes,
            growths: mask.growths + color.growths,
            shrinks: mask.shrinks + color.shrinks,
            glyphs_evicted: mask.glyphs_evicted + color.glyphs_evicted,
            growth_failures: mask.growth_failures + color.growth_failures,
            texture_copies: mask.texture_copies + color.texture_copies,
            texture_copy_bytes: mask.texture_copy_bytes + color.texture_copy_bytes,
            mask_size: self.mask_atlas.size,
            color_size: self.color_atlas.size,
        }
    }

    /// Caps growth of both atlases at `max_size` texels per side.
    ///
    /// The cap is clamped to the adapter's `max_texture_dimension_2d` and to the
    /// size each atlas has already reached, so it can bound future growth but
    /// never invalidates glyphs that are already cached. Once an atlas is at the
    /// cap and every sized glyph in it is in use, preparing text that needs a
    /// new glyph fails with [`crate::PrepareError::AtlasFull`] and
    /// [`AtlasStatistics::growth_failures`] counts the refusal.
    pub fn set_max_size(&mut self, max_size: u32) {
        self.mask_atlas.set_max_size(max_size);
        self.color_atlas.set_max_size(max_size);
    }

    /// Resets the counters returned by [`TextAtlas::statistics`].
    pub fn reset_statistics(&mut self) {
        self.mask_atlas.stats = InnerStatistics::default();
        self.color_atlas.stats = InnerStatistics::default();
    }

    pub(crate) fn grow(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        content_type: ContentType,
    ) -> bool {
        let did_grow = match content_type {
            ContentType::Mask => self.mask_atlas.grow(device, queue),
            ContentType::Color => self.color_atlas.grow(device, queue),
        };

        if did_grow {
            self.rebind(device);
        }

        did_grow
    }

    pub(crate) fn inner_for_content_mut(&mut self, content_type: ContentType) -> &mut InnerAtlas {
        match content_type {
            ContentType::Color => &mut self.color_atlas,
            ContentType::Mask => &mut self.mask_atlas,
        }
    }

    pub(crate) fn get_or_create_pipeline(
        &self,
        device: &Device,
        multisample: MultisampleState,
        depth_stencil: Option<DepthStencilState>,
    ) -> RenderPipeline {
        self.cache
            .get_or_create_pipeline(device, self.format, multisample, depth_stencil)
    }

    fn rebind(&mut self, device: &wgpu::Device) {
        self.bind_group = self.cache.create_atlas_bind_group(
            device,
            &self.color_atlas.texture_view,
            &self.mask_atlas.texture_view,
        );
    }
}
