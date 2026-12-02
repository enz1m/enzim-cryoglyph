# Validation

The library tests cover eviction order, texture copy readback, growth caps,
atlas shrinkage, and fractional baseline placement.

```sh
cargo check --all-targets
cargo fmt --all -- --check
cargo test --lib -- --include-ignored --test-threads=1
cargo clippy --all-targets
```

The ignored GPU tests require a Vulkan adapter and installed fonts.
