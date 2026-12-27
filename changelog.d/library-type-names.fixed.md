A structure named like a vector or matrix, such as `Vec3`, no longer becomes the target's own vector in WGSL, where its buffers had the wrong layout, or clashes with glam's in Rust.
