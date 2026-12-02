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

/// Drop the least recently used *sized* glyph from `glyph_cache`, returning the
/// atlas allocation it owned so the caller can deallocate it.
///
/// Unsized entries (`atlas_id == None`, a glyph that was rasterized but has no
/// pixels) own no allocation, so they are popped and skipped. `None` means the
/// cache cannot give anything back: it is empty, or the least recently used
/// glyph is still in use this frame.
///
/// This is the eviction body lifted out of
/// [`InnerAtlas::try_allocate`] unchanged — same `peek_lru`/`pop_lru` order,
/// same in-use guards, same return conditions. Lifting it makes the `lru`
/// operations the atlas depends on testable without a `wgpu` device, which is
/// what lets the `lru 0.16 -> 0.18` security bump carry behavior evidence that
/// does not require a GPU (see `FORK.md`).
pub(crate) fn evict_least_recently_used_entry(
    glyph_cache: &mut LruCache<CacheKey, GlyphDetails, Hasher>,
    generation: usize,
) -> Option<(AllocId, u64)> {
    let (_, mut value) = glyph_cache.peek_lru()?;

    // Find a glyph with an actual size
    while value.atlas_id.is_none() {
        // All sized glyphs are in use, cache is full
        if value.last_used == generation {
            return None;
        }

        let _ = glyph_cache.pop_lru();

        (_, value) = glyph_cache.peek_lru()?;
    }

    // All sized glyphs are in use, cache is full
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

/// Instrumentation counters for a [`TextAtlas`].
///
/// Atlas growth used to re-rasterize and re-upload every
/// cached glyph on the CPU. These counters make the mechanism observable, so a
/// gate can assert that growth costs zero rasterizations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AtlasStatistics {
    /// Glyphs rasterized (`SwashCache::get_image_uncached`) while preparing
    /// text. Only glyphs that were not already in the atlas are counted.
    pub glyphs_rasterized: u64,
    /// Of those, the glyphs whose bitmap was empty (a space, say) and so were
    /// never uploaded. `glyphs_rasterized - glyphs_without_pixels` is the exact
    /// number of glyph uploads a correct atlas performs.
    pub glyphs_without_pixels: u64,
    /// Glyphs rasterized *again* because the atlas grew. This must stay `0`.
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
    /// Frame counter bumped by `trim`. A glyph whose `last_used` equals it was
    /// touched since the last trim and is in use this frame. It replaces a
    /// per-frame `HashSet` of in-use keys (upstream cryoglyph f4e7e4e).
    pub generation: usize,
    pub max_texture_dimension_2d: u32,
    /// The adapter's hard limit; `max_texture_dimension_2d` is the effective
    /// cap and may be lowered below it as a VRAM budget.
    pub adapter_max_texture_dimension_2d: u32,
    pub stats: InnerStatistics,
}

impl InnerAtlas {
    const INITIAL_SIZE: u32 = 256;
    /// Number of `trim()` cycles a glyph may sit unused before being evicted.
    /// Trims follow drawn frames of every window sharing the atlas, so this is
    /// a few seconds of continuous redraws.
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

    /// Caps atlas growth at `max_size` texels per side, clamped to the range
    /// the atlas can actually honour: never above the adapter limit and never
    /// below the current size, which is already allocated.
    ///
    /// A VRAM budget for the text atlas, and the only way to
    /// exercise the exhaustion path on an adapter whose limit is 8192+.
    pub(crate) fn set_max_size(&mut self, max_size: u32) {
        self.max_texture_dimension_2d = max_size
            .min(self.adapter_max_texture_dimension_2d)
            .max(self.size);
    }

    pub fn num_channels(&self) -> usize {
        self.kind.num_channels()
    }

    /// Grows the atlas, preserving every already-cached glyph with a single GPU
    /// texture-to-texture copy.
    ///
    /// This used to allocate the replacement texture and then
    /// walk `glyph_cache`, calling `SwashCache::get_image_uncached` and
    /// `Queue::write_texture` once per cached glyph — an unbounded main-thread
    /// CPU and upload spike at every 256 -> 512 -> 1024 ... boundary. The packer
    /// grows in place and keeps every existing allocation at its current
    /// coordinates, so copying the old `size x size` region to the origin of the
    /// new texture reproduces the old contents exactly. It takes neither a
    /// `FontSystem` nor a `SwashCache`, so growth *cannot* rasterize.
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

        // Preserve the cached glyphs with one GPU copy. Queue writes staged
        // earlier this frame are flushed before the command buffers of the next
        // submission, so glyphs uploaded moments ago are included. `old_texture`
        // is dropped below, but wgpu keeps the resource alive until the
        // submission that reads it has completed.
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

    /// Reallocates the atlas to a smaller power-of-two texture (`>= target_size`
    /// and `< self.size`) and preserves every live glyph via GPU
    /// texture-to-texture copies with zero CPU re-rasterization.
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

#[cfg(test)]
mod eviction_tests {
    //! Renderer-independent behavior gates for the glyph cache's `lru` usage
    //!.
    //!
    //! These drive the REAL [`evict_least_recently_used`] — the body
    //! [`InnerAtlas::try_allocate`] calls — over the REAL cache type
    //! (`LruCache<CacheKey, GlyphDetails, Hasher>`), performing the exact
    //! operations and order the atlas performs: `unbounded_with_hasher`,
    //! `get_or_insert` on insertion, `get` when a glyph is reused, then
    //! `peek_lru`/`pop_lru` when the packer is full.
    //!
    //! BOUNDARY: this is the cache-eviction contract only. It allocates no
    //! `wgpu` device, uploads nothing, and therefore says nothing about GPU
    //! atlas growth or the texture-copy path; those require a working GPU.

    use super::*;
    use crate::{CacheKey, GlyphDetails, GpuCacheStatus};
    use cosmic_text::{CacheKeyFlags, fontdb};

    fn key(glyph_id: u16) -> CacheKey {
        CacheKey::new(
            fontdb::ID::dummy(),
            glyph_id,
            16.0,
            (0.0, 0.0),
            fontdb::Weight::NORMAL,
            CacheKeyFlags::empty(),
        )
        .0
    }

    /// A glyph exactly as `text_render` builds it: `atlas_id = Some(..)` for a
    /// glyph that owns atlas space, `None` for one rasterized without pixels.
    fn details(atlas_id: Option<AllocId>) -> GlyphDetails {
        GlyphDetails {
            width: 4,
            height: 4,
            gpu_cache: GpuCacheStatus::SkipRasterization,
            atlas_id,
            top: 0,
            left: 0,
            last_used: STALE,
        }
    }

    /// The atlas's current frame and an earlier one: a glyph last used in
    /// `STALE` is evictable during `NOW`.
    const NOW: usize = 7;
    const STALE: usize = 6;

    fn mark_in_use(cache: &mut LruCache<CacheKey, GlyphDetails, Hasher>, key: &CacheKey) {
        cache.peek_mut(key).expect("cached").last_used = NOW;
    }

    fn cache() -> LruCache<CacheKey, GlyphDetails, Hasher> {
        LruCache::unbounded_with_hasher(Hasher::default())
    }

    /// The insertion the renderer performs (`get_or_insert`, never `insert`).
    fn insert(
        cache: &mut LruCache<CacheKey, GlyphDetails, Hasher>,
        glyph_id: u16,
        atlas_id: Option<AllocId>,
    ) -> CacheKey {
        let cache_key = key(glyph_id);
        let _ = cache.get_or_insert(cache_key, || details(atlas_id));
        cache_key
    }

    fn alloc(id: u32) -> AllocId {
        AllocId::deserialize(id)
    }

    #[test]
    fn evicts_the_least_recently_used_sized_glyph() {
        let mut cache = cache();
        let oldest = insert(&mut cache, 1, Some(alloc(11)));
        let newest = insert(&mut cache, 2, Some(alloc(22)));

        let freed = evict_least_recently_used(&mut cache, NOW);

        assert_eq!(freed, Some(alloc(11)), "the oldest allocation is returned");
        assert!(cache.peek(&oldest).is_none(), "the oldest entry is gone");
        assert!(cache.peek(&newest).is_some(), "the newest entry is kept");
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn a_get_promotes_a_glyph_so_the_other_one_is_evicted() {
        let mut cache = cache();
        let first = insert(&mut cache, 1, Some(alloc(11)));
        let second = insert(&mut cache, 2, Some(alloc(22)));

        // Reusing a cached glyph in a later frame goes through `get`, which is
        // the ONLY thing that makes `first` newer than `second`.
        assert!(cache.get(&first).is_some(), "the reused glyph is cached");

        let freed = evict_least_recently_used(&mut cache, NOW);

        assert_eq!(
            freed,
            Some(alloc(22)),
            "after the get, the untouched glyph is the least recently used"
        );
        assert!(cache.peek(&first).is_some(), "the reused glyph survives");
        assert!(
            cache.peek(&second).is_none(),
            "the untouched glyph is evicted"
        );
    }

    #[test]
    fn unsized_entries_are_dropped_until_a_sized_one_is_found() {
        let mut cache = cache();
        let empty_glyph = insert(&mut cache, 1, None);
        let sized = insert(&mut cache, 2, Some(alloc(22)));
        let kept = insert(&mut cache, 3, Some(alloc(33)));

        let freed = evict_least_recently_used(&mut cache, NOW);

        assert_eq!(freed, Some(alloc(22)), "the first sized glyph is freed");
        assert!(
            cache.peek(&empty_glyph).is_none(),
            "the pixel-less glyph ahead of it is dropped, not skipped in place"
        );
        assert!(cache.peek(&sized).is_none());
        assert!(cache.peek(&kept).is_some(), "later glyphs are untouched");
    }

    #[test]
    fn a_glyph_in_use_this_frame_is_never_evicted() {
        let mut cache = cache();
        let busy = insert(&mut cache, 1, Some(alloc(11)));
        let _later = insert(&mut cache, 2, Some(alloc(22)));
        mark_in_use(&mut cache, &busy);

        let freed = evict_least_recently_used(&mut cache, NOW);

        assert_eq!(
            freed, None,
            "eviction refuses rather than freeing a live glyph"
        );
        assert_eq!(cache.len(), 2, "and it leaves the cache untouched");
        assert!(cache.peek(&busy).is_some());
    }

    #[test]
    fn an_unsized_glyph_in_use_stops_the_scan() {
        let mut cache = cache();
        let busy_empty = insert(&mut cache, 1, None);
        let sized = insert(&mut cache, 2, Some(alloc(22)));
        mark_in_use(&mut cache, &busy_empty);

        let freed = evict_least_recently_used(&mut cache, NOW);

        assert_eq!(freed, None, "an in-use pixel-less glyph is not popped past");
        assert_eq!(cache.len(), 2);
        assert!(cache.peek(&sized).is_some());
    }

    #[test]
    fn an_empty_cache_frees_nothing() {
        let mut cache = cache();

        assert_eq!(evict_least_recently_used(&mut cache, NOW), None);
        assert_eq!(cache.len(), 0);
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;

    fn gpu() -> (Device, Queue) {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(descriptor);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .expect("GPU tests require a Vulkan adapter");
        pollster::block_on(adapter.request_device(&Default::default())).unwrap()
    }

    fn read_origin(device: &Device, queue: &Queue, atlas: &InnerAtlas) -> Vec<u8> {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("atlas readback"),
            size: 256 * 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            atlas.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: None,
                },
            },
            Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        let (send, recv) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                send.send(result).unwrap();
            });
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        recv.recv().unwrap().unwrap();
        let mapped = buffer
            .slice(..)
            .get_mapped_range()
            .expect("the mapped buffer reads back");
        let row_bytes = 4 * atlas.num_channels();
        let result = mapped
            .chunks(256)
            .flat_map(|row| row[..row_bytes].iter().copied())
            .collect();
        drop(mapped);
        buffer.unmap();
        result
    }

    #[test]
    #[ignore = "requires a Vulkan adapter; run explicitly"]
    fn growth_preserves_mask_and_color_texels() {
        let (device, queue) = gpu();
        for kind in [Kind::Mask, Kind::Color { srgb: true }] {
            let mut atlas = InnerAtlas::new(&device, &queue, kind);
            let pixels: Vec<u8> = (0..16 * atlas.num_channels())
                .map(|i| (i * 3 + 17) as u8)
                .collect();
            queue.write_texture(
                atlas.texture.as_image_copy(),
                &pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * atlas.num_channels() as u32),
                    rows_per_image: None,
                },
                Extent3d {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
            );
            assert_eq!(read_origin(&device, &queue, &atlas), pixels);
            assert!(atlas.grow(&device, &queue));
            assert_eq!(atlas.size, 512);
            assert_eq!(read_origin(&device, &queue, &atlas), pixels);
            assert_eq!(atlas.stats.texture_copies, 1);
            assert_eq!(atlas.stats.glyphs_rerasterized_on_growth, 0);
        }
    }

    #[test]
    #[ignore = "requires a Vulkan adapter; run explicitly"]
    fn growth_cap_keeps_existing_allocation() {
        let (device, queue) = gpu();
        let mut atlas = InnerAtlas::new(&device, &queue, Kind::Mask);
        atlas.set_max_size(1);
        assert_eq!(atlas.max_texture_dimension_2d, 256);
        assert!(!atlas.grow(&device, &queue));
        assert_eq!(atlas.stats.growth_failures, 1);
        atlas.set_max_size(512);
        assert!(atlas.grow(&device, &queue));
        atlas.set_max_size(1);
        assert_eq!(atlas.max_texture_dimension_2d, 512);
        assert!(!atlas.grow(&device, &queue));
    }

    #[test]
    #[ignore = "requires a Vulkan adapter; run explicitly"]
    fn shrink_reclaims_vram_and_renders_pixel_identical() {
        use crate::{
            Attrs, Buffer, Cache, Color, Family, FontSystem, Metrics, Resolution, Shaping,
            SwashCache, TextArea, TextBounds, TextRenderer, Viewport,
        };
        use std::time::Instant;

        let (device, queue) = gpu();
        let format = TextureFormat::Rgba8UnormSrgb;
        let cache = Cache::new(&device);
        let mut viewport = Viewport::new(&device, &cache);
        let render_w = 1024u32;
        let render_h = 512u32;
        viewport.update(
            &queue,
            Resolution {
                width: render_w,
                height: render_h,
            },
        );

        let mut font_system = FontSystem::new();
        let mut swash_cache = SwashCache::new();

        let render_target = device.create_texture(&TextureDescriptor {
            label: Some("shrink verify target"),
            size: Extent3d {
                width: render_w,
                height: render_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let render_view = render_target.create_view(&TextureViewDescriptor::default());

        let read_target = |device: &Device, queue: &Queue, tex: &Texture| -> Vec<u8> {
            let bpr = render_w * 4;
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("target readback"),
                size: u64::from(bpr * render_h),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&Default::default());
            enc.copy_texture_to_buffer(
                tex.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bpr),
                        rows_per_image: None,
                    },
                },
                Extent3d {
                    width: render_w,
                    height: render_h,
                    depth_or_array_layers: 1,
                },
            );
            queue.submit(Some(enc.finish()));
            let (tx, rx) = std::sync::mpsc::channel();
            buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                tx.send(r).unwrap();
            });
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            rx.recv().unwrap().unwrap();
            let data = buf.slice(..).get_mapped_range().unwrap().to_vec();
            buf.unmap();
            data
        };

        let render_once = |atlas: &mut TextAtlas,
                           renderer: &mut TextRenderer,
                           font_system: &mut FontSystem,
                           swash_cache: &mut SwashCache,
                           buffers: &[Buffer]| {
            let mut enc = device.create_command_encoder(&Default::default());
            let areas: Vec<TextArea<'_>> = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| TextArea {
                    text: b.layout_runs(),
                    left: 8.0,
                    top: 8.0 + (i as f32) * 24.0,
                    scale: 1.0,
                    bounds: TextBounds {
                        left: 0,
                        top: 0,
                        right: render_w as i32,
                        bottom: render_h as i32,
                    },
                    default_color: Color::rgb(240, 244, 248),
                })
                .collect();
            renderer
                .prepare(
                    &device,
                    &queue,
                    &mut enc,
                    font_system,
                    atlas,
                    &viewport,
                    areas,
                    swash_cache,
                )
                .unwrap();
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("shrink verify pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &render_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                renderer.render(atlas, &viewport, &mut pass).unwrap();
            }
            queue.submit(Some(enc.finish()));
            atlas.trim();
        };

        // Multi-language, multi-size burst corpus (Latin, CJK, Cyrillic, Greek, Arabic, Emoji)
        // Generate enough distinct CJK + multi-script + color emoji glyphs across sizes 16..96px
        // to drive both mask and color atlases well past 1024x1024.
        let cjk_block_1: String = (0x4E00u32..0x4EE0u32).filter_map(char::from_u32).collect();
        let cjk_block_2: String = (0x4EE0u32..0x4FC0u32).filter_map(char::from_u32).collect();
        let emoji_block: String = (0x1F600u32..0x1F650u32)
            .filter_map(char::from_u32)
            .collect();
        let burst_texts: Vec<String> = vec![
            cjk_block_1,
            cjk_block_2,
            "한국어 글꼴 렌더링 성능 테스트 메모리 최적화 그래픽 아틀라스 축소 검증 가나다라마바사아자차카타파하".into(),
            "Кириллица проверка рендеринга шрифтов и производительности атласа глифов АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ".into(),
            "Ελληνικά δοκιμή απόδοσης γραμματοσειρών και διαχείρισης μνήμης υφών ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ".into(),
            "العربية اختبار عرض الخطوط وتقليص ذاكرة أطلس الحروف الرسومية".into(),
            emoji_block,
        ];
        let mut burst_buffers = Vec::new();
        for &size in &[18.0f32, 28.0, 42.0, 64.0, 88.0] {
            for txt in &burst_texts {
                let mut buf = Buffer::new(&mut font_system, Metrics::new(size, size * 1.2));
                buf.set_size(Some(1000.0), Some(500.0));
                buf.set_text(
                    txt,
                    &Attrs::new().family(Family::SansSerif),
                    Shaping::Advanced,
                    None,
                );
                buf.shape_until_scroll(&mut font_system, false);
                burst_buffers.push(buf);
            }
        }

        // Steady-state small UI text
        let mut ui_buf = Buffer::new(&mut font_system, Metrics::new(14.0, 20.0));
        ui_buf.set_size(Some(480.0), Some(100.0));
        ui_buf.set_text(
            "Settings — Display & Appearance (100% scale, 60 Hz)",
            &Attrs::new().family(Family::SansSerif),
            Shaping::Advanced,
            None,
        );
        ui_buf.shape_until_scroll(&mut font_system, false);
        let ui_buffers = vec![ui_buf];

        let mut shrink_times_us = Vec::new();
        for trial in 0..5 {
            let mut atlas = TextAtlas::new(&device, &queue, &cache, format);
            let mut renderer =
                TextRenderer::new(&mut atlas, &device, wgpu::MultisampleState::default(), None);

            // Phase 1: Burst of many sizes and languages
            for chunk in burst_buffers.chunks(4) {
                render_once(
                    &mut atlas,
                    &mut renderer,
                    &mut font_system,
                    &mut swash_cache,
                    chunk,
                );
            }
            let peak_stats = atlas.statistics();
            let peak_bytes = u64::from(peak_stats.mask_size) * u64::from(peak_stats.mask_size)
                + u64::from(peak_stats.color_size) * u64::from(peak_stats.color_size) * 4;
            assert!(
                peak_stats.mask_size >= 1024,
                "expected burst to grow mask atlas to >=1024, got {}",
                peak_stats.mask_size
            );

            // Phase 2: Switch to steady-state UI text and capture reference frame BEFORE shrink
            render_once(
                &mut atlas,
                &mut renderer,
                &mut font_system,
                &mut swash_cache,
                &ui_buffers,
            );
            let before_pixels = read_target(&device, &queue, &render_target);
            let non_black = before_pixels
                .chunks_exact(4)
                .filter(|p| p[0] > 0 || p[1] > 0 || p[2] > 0)
                .count();
            assert!(
                non_black > 100,
                "reference frame must contain rendered text"
            );

            let rast_before_shrink = atlas.statistics().glyphs_rasterized;

            // Phase 3: Render steady-state UI frames past STALE_GRACE_TRIMS + SHRINK_HYSTERESIS_TRIMS
            let mut shrink_us = 0u128;
            for _ in 0..(InnerAtlas::STALE_GRACE_TRIMS
                + InnerAtlas::SHRINK_HYSTERESIS_TRIMS as usize
                + 4)
            {
                let prev_shrinks = atlas.statistics().shrinks;
                let t0 = Instant::now();
                render_once(
                    &mut atlas,
                    &mut renderer,
                    &mut font_system,
                    &mut swash_cache,
                    &ui_buffers,
                );
                let dt = t0.elapsed().as_micros();
                if atlas.statistics().shrinks > prev_shrinks {
                    shrink_us = dt;
                }
            }
            shrink_times_us.push(shrink_us);

            let post_stats = atlas.statistics();
            let post_bytes = u64::from(post_stats.mask_size) * u64::from(post_stats.mask_size)
                + u64::from(post_stats.color_size) * u64::from(post_stats.color_size) * 4;

            // Render one more frame after shrink and verify pixel-exact equality
            render_once(
                &mut atlas,
                &mut renderer,
                &mut font_system,
                &mut swash_cache,
                &ui_buffers,
            );
            let after_pixels = read_target(&device, &queue, &render_target);

            assert_eq!(
                before_pixels, after_pixels,
                "rendered pixels after shrink must match pre-shrink frame byte-for-byte"
            );
            assert!(
                post_stats.shrinks >= 1,
                "expected at least 1 shrink, got {}",
                post_stats.shrinks
            );
            assert_eq!(
                post_stats.glyphs_rasterized, rast_before_shrink,
                "shrink must not re-rasterize any live glyph"
            );
            assert!(
                post_bytes < peak_bytes,
                "expected GPU texture bytes to shrink: peak={peak_bytes}, post={post_bytes}"
            );

            if trial == 0 {
                eprintln!(
                    "TEXT_ATLAS_BENCH peak_mask={} peak_color={} peak_bytes={} post_mask={} post_color={} post_bytes={} evicted={} shrinks={} rast_delta={}",
                    peak_stats.mask_size,
                    peak_stats.color_size,
                    peak_bytes,
                    post_stats.mask_size,
                    post_stats.color_size,
                    post_bytes,
                    post_stats.glyphs_evicted,
                    post_stats.shrinks,
                    post_stats.glyphs_rasterized - rast_before_shrink,
                );
            }
        }
        eprintln!("TEXT_ATLAS_SHRINK_FRAME_US={shrink_times_us:?}");
    }

    /// A renderer that sat idle while another renderer's frames evicted its
    /// glyphs and shrank the shared atlas draws the same pixels once it
    /// prepares again, at scale 1 and 2.
    #[test]
    #[ignore = "requires a Vulkan adapter; run explicitly"]
    fn evicted_glyphs_of_an_idle_renderer_render_identically_after_shrink() {
        use crate::{
            Attrs, Buffer, Cache, Color, Family, FontSystem, Metrics, Resolution, Shaping,
            SwashCache, TextArea, TextBounds, TextRenderer, Viewport,
        };

        let (device, queue) = gpu();
        let format = TextureFormat::Rgba8UnormSrgb;
        let (width, height) = (1024u32, 1024u32);
        let cache = Cache::new(&device);
        let mut viewport = Viewport::new(&device, &cache);
        viewport.update(&queue, Resolution { width, height });
        let mut font_system = FontSystem::new();
        let mut swash_cache = SwashCache::new();
        let target = device.create_texture(&TextureDescriptor {
            label: Some("idle renderer target"),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&TextureViewDescriptor::default());

        let shape = |font_system: &mut FontSystem, text: &str, size: f32| {
            let mut buffer = Buffer::new(font_system, Metrics::new(size, size * 1.25));
            buffer.set_size(Some(width as f32), Some(height as f32));
            buffer.set_text(
                text,
                &Attrs::new().family(Family::SansSerif),
                Shaping::Advanced,
                None,
            );
            buffer.shape_until_scroll(font_system, false);
            buffer
        };

        let frame = |atlas: &mut TextAtlas,
                     renderer: &mut TextRenderer,
                     font_system: &mut FontSystem,
                     swash_cache: &mut SwashCache,
                     buffers: &[(Buffer, f32)],
                     read: bool|
         -> Option<Vec<u8>> {
            let mut encoder = device.create_command_encoder(&Default::default());
            let areas = buffers
                .iter()
                .enumerate()
                .map(|(i, (buffer, scale))| TextArea {
                    text: buffer.layout_runs(),
                    left: 4.0,
                    top: 4.0 + i as f32 * 60.0,
                    scale: *scale,
                    bounds: TextBounds {
                        left: 0,
                        top: 0,
                        right: width as i32,
                        bottom: height as i32,
                    },
                    default_color: Color::rgb(255, 255, 255),
                });
            renderer
                .prepare(
                    &device,
                    &queue,
                    &mut encoder,
                    font_system,
                    atlas,
                    &viewport,
                    areas,
                    swash_cache,
                )
                .unwrap();
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                renderer.render(atlas, &viewport, &mut pass).unwrap();
            }
            let readback = read.then(|| {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: u64::from(width * 4 * height),
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                encoder.copy_texture_to_buffer(
                    target.as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: &buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(width * 4),
                            rows_per_image: None,
                        },
                    },
                    Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                );
                buffer
            });
            queue.submit(Some(encoder.finish()));
            atlas.trim();
            readback.map(|buffer| {
                buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                let pixels = buffer.slice(..).get_mapped_range().unwrap().to_vec();
                buffer.unmap();
                pixels
            })
        };

        let idle = [
            (
                shape(&mut font_system, "Ångström Ωμέγα Жизнь 東京 😀🎉", 20.0),
                1.0,
            ),
            (
                shape(&mut font_system, "Ångström Ωμέγα Жизнь 東京 😀🎉", 20.0),
                2.0,
            ),
        ];
        // Growth evicts glyphs from earlier frames first, so one frame has
        // to use over 512² texels of glyphs.
        let text: String = (0x4E00u32..0x4F40).filter_map(char::from_u32).collect();
        let burst = [
            (shape(&mut font_system, &text, 64.0), 1.0),
            (shape(&mut font_system, &text, 80.0), 1.0),
        ];
        let steady = [(shape(&mut font_system, "Settings", 14.0), 1.0)];

        let mut atlas = TextAtlas::new(&device, &queue, &cache, format);
        let mut idle_renderer =
            TextRenderer::new(&mut atlas, &device, wgpu::MultisampleState::default(), None);
        let mut busy_renderer =
            TextRenderer::new(&mut atlas, &device, wgpu::MultisampleState::default(), None);

        let before = frame(
            &mut atlas,
            &mut idle_renderer,
            &mut font_system,
            &mut swash_cache,
            &idle,
            true,
        )
        .unwrap();
        frame(
            &mut atlas,
            &mut busy_renderer,
            &mut font_system,
            &mut swash_cache,
            &burst,
            false,
        );
        let grown = atlas.statistics();
        assert!(grown.mask_size >= InnerAtlas::EVICTION_MIN_SIZE);
        for _ in 0..InnerAtlas::STALE_GRACE_TRIMS + InnerAtlas::SHRINK_HYSTERESIS_TRIMS as usize + 2
        {
            frame(
                &mut atlas,
                &mut busy_renderer,
                &mut font_system,
                &mut swash_cache,
                &steady,
                false,
            );
        }
        let shrunk = atlas.statistics();
        assert!(shrunk.shrinks >= 1, "no shrink: {shrunk:?}");
        assert!(shrunk.mask_size < grown.mask_size);

        let after = frame(
            &mut atlas,
            &mut idle_renderer,
            &mut font_system,
            &mut swash_cache,
            &idle,
            true,
        )
        .unwrap();
        assert!(
            atlas.statistics().glyphs_rasterized > shrunk.glyphs_rasterized,
            "the idle renderer's glyphs should have been evicted and rasterized again"
        );
        assert!(before.iter().any(|&byte| byte != 0));
        assert!(before == after, "pixels changed after eviction and shrink");
    }
}
