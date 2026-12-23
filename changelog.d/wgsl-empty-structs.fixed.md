WGSL output gives a struct that is empty, or holds only textures and samplers,
a placeholder `unused: u32` member. WGSL rejects a struct without members.
