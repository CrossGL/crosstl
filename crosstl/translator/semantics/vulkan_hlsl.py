"""HLSL compiled for Vulkan by DXC. Direct3D's input semantics do not include point coordinates."""

VULKAN_HLSL = "hlsl-vulkan"
SPIRV_GUARD = (
    "#ifndef __spirv__\n"
    "#error The hlsl-vulkan profile requires DXC -spirv\n"
    "#endif\n"
)


def request_vulkan_hlsl(program, profile):
    """Select the SPIR-V built-ins before HLSL canonicalization drops their GLSL names."""
    if str(profile).strip().lower().replace("_", "-") == VULKAN_HLSL:
        program.annotations[VULKAN_HLSL] = True
