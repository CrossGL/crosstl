The importer fuzz campaign in `tests/conformance/fuzz/targets.py` mutates inputs
from `tests/` and `examples/`. It also exercises unchanged fixtures for CrossGL
and languages without a program printer, so those inputs can reach lowering
and code generation.

The Mojo, Rust and Slang files are fixed CrossTL outputs for examples from
the time they were added. The WGSL storage and texture shaders and the WebGL 2
vertex and fragment shaders are handwritten. Their suffixes preserve the
shader stage when the worker replays a failure.
