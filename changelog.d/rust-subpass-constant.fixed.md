Rust output uses a constant zero coordinate for Vulkan input attachments, so subpass reads validate even without optimization. Rust input recognizes the corresponding typed inline image read.
