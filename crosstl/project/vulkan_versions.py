"""The Vulkan version the compute runtime asks for and the SPIR-V versions it may then load.

``VkApplicationInfo::apiVersion`` is the highest version of the API an application may use, and a device then behaves
as the lower of that version and its own (Vulkan 1.3 specification, section 4.2, "Instances"). Each version accepts
SPIR-V up to one version of its own (appendix A, "Versions and Formats"): 1.0 for Vulkan 1.0, 1.3 for 1.1, 1.5 for 1.2 and
1.6 from 1.3 on. A loader from Vulkan 1.0 has no ``vkEnumerateInstanceVersion`` and refuses any other version.

The Python ``vulkan`` binding defines ``VK_API_VERSION_1_0`` alone, so the versions are packed here.
"""

from __future__ import annotations

import struct
from typing import Any

from .runtime_verification import RuntimeAdapterSetupError

_SPIRV_MAGIC = 0x07230203
# The newest version whose rules the runtime follows, and the highest SPIR-V version of each Vulkan version.
_NEWEST = (1, 3)
_SPIRV_VERSIONS = {(1, 0): (1, 0), (1, 1): (1, 3), (1, 2): (1, 5), (1, 3): (1, 6)}


def _unpacked(version: int) -> tuple[int, int]:
    """The major and minor numbers of a packed ``VkApplicationInfo::apiVersion``."""
    return version >> 22 & 0x7F, version >> 12 & 0x3FF


def packed(version: tuple[int, int]) -> int:
    return version[0] << 22 | version[1] << 12


def instance_version(vk: Any) -> tuple[int, int]:
    """The highest version the loader accepts, up to the newest one the runtime follows."""
    enumerate_version = getattr(vk, "vkEnumerateInstanceVersion", None)
    if not callable(enumerate_version):
        return 1, 0
    try:
        return min(_unpacked(int(enumerate_version())), _NEWEST)
    except (
        Exception
    ):  # The binding raises its own error where the loader lacks the function.
        return 1, 0


def check_spirv_version(
    code: bytes, requested: tuple[int, int], properties: Any
) -> None:
    """Refuse a module whose SPIR-V version the device does not accept at the requested Vulkan version."""
    if len(code) < 8:
        return
    magic, word = struct.unpack_from("<II", code)
    if magic != _SPIRV_MAGIC:
        return
    device = getattr(properties, "apiVersion", None)
    version = min(requested, _unpacked(int(device))) if device else requested
    module = (word >> 16 & 0xFF, word >> 8 & 0xFF)
    accepted = _SPIRV_VERSIONS[min(version, _NEWEST)]
    if module > accepted:
        raise RuntimeAdapterSetupError(
            f"The SPIR-V {module[0]}.{module[1]} module needs a newer Vulkan device: Vulkan {version[0]}.{version[1]} "
            f"accepts SPIR-V up to {accepted[0]}.{accepted[1]}.",
            details={
                "target": "vulkan",
                "reasonKind": "spirv-version-unsupported",
                "spirvVersion": f"{module[0]}.{module[1]}",
                "vulkanVersion": f"{version[0]}.{version[1]}",
                "maximumSpirvVersion": f"{accepted[0]}.{accepted[1]}",
            },
        )
