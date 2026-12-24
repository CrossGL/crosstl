Rust and Mojo output now write a CrossGL `@union_layout` structure with one `CrossGLUnionStorage` word that its
members reinterpret, as SPIR-V, WGSL and Slang output do, so writing one member and reading another returns the
stored bits. They used to refuse every such structure; a member view the storage words cannot express is still
refused with a typed diagnostic (#4774).
