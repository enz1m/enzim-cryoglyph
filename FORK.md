# Fork provenance

Upstream: https://github.com/iced-rs/cryoglyph

Base: `b4576782d7c22ecef973d32cf5b18881ad14fe89` (crate 0.1.0).
The fork includes upstream through `cf38ed5ea0cfe95270b31ced2910560a7fcc5003`,
with support for wgpu 30 and etagere 0.3.

- Pin wgpu and cosmic-text by public Git revision and require lru 0.18.2.
  Native development enables Vulkan as a development dependency.
- Preserve glyphs with GPU copies during atlas growth and shrinkage.
- Cap future atlas growth and reclaim unused space from underused atlases.
- Round the baseline and glyph offsets together.

The fork retains upstream examples, benchmarks, text samples, and licenses.
