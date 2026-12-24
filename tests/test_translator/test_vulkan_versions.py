"""The Vulkan version the compute runtime requests, and the SPIR-V modules it refuses at that version."""

import struct
from types import SimpleNamespace

import pytest

from crosstl.project import vulkan_versions
from crosstl.project.native_runtime_drivers import (
    VulkanComputeRuntime,
    _VulkanDispatchContext,
)
from crosstl.project.runtime_verification import RuntimeAdapterSetupError
from tests.test_translator.test_native_runtime_drivers import _fake_vulkan_module


def _module(major, minor):
    return struct.pack("<5I", 0x07230203, major << 16 | minor << 8, 0, 1, 0)


def _vulkan(loader, device=(1, 4)):
    vk = _fake_vulkan_module(instance_extensions=[])
    if loader is not None:
        vk.vkEnumerateInstanceVersion = lambda: vulkan_versions.packed(loader) | 280
    limits = SimpleNamespace(
        maxComputeWorkGroupCount=[1] * 3,
        maxComputeWorkGroupSize=[1] * 3,
        maxComputeWorkGroupInvocations=1,
    )
    vk.vkGetPhysicalDeviceProperties = lambda _device: SimpleNamespace(
        deviceName="Fake GPU", limits=limits, apiVersion=vulkan_versions.packed(device)
    )
    vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2
    vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3
    vk.VkDeviceQueueCreateInfo = vk.VkDeviceCreateInfo = lambda **fields: fields
    vk.vkCreateDevice = lambda *_: "device"
    vk.vkGetDeviceQueue = lambda *_: "queue"
    return vk


def _create_device(vk, code):
    context = _VulkanDispatchContext(
        vk=vk,
        runtime=VulkanComputeRuntime(module_loader=lambda _name: vk),
        shader_code=code,
        entry_point="main",
        buffers=(),
        workgroup_count=(1, 1, 1),
    )
    context._create_device_context()


@pytest.mark.parametrize(
    "loader,requested",
    [(None, (1, 0)), ((1, 0), (1, 0)), ((1, 1), (1, 1)), ((1, 4), (1, 3))],
)
def test_the_instance_asks_for_the_version_the_loader_supports(loader, requested):
    vk = _vulkan(loader)

    VulkanComputeRuntime(module_loader=lambda _name: vk)._create_instance(vk)

    application = vk.created[0]["pApplicationInfo"]
    assert application["apiVersion"] == vulkan_versions.packed(requested)


def test_a_loader_without_the_version_query_gets_the_first_version():
    vk = _vulkan((1, 3))

    def missing():
        raise RuntimeError("vkEnumerateInstanceVersion is not exported")

    vk.vkEnumerateInstanceVersion = missing

    assert vulkan_versions.instance_version(vk) == (1, 0)


@pytest.mark.parametrize(
    "loader,device,module",
    [
        (None, (1, 3), (1, 0)),
        ((1, 1), (1, 3), (1, 3)),
        ((1, 4), (1, 2), (1, 5)),
        ((1, 4), (1, 4), (1, 6)),
    ],
)
def test_modules_within_the_version_are_loaded(loader, device, module):
    _create_device(_vulkan(loader, device), _module(*module))


@pytest.mark.parametrize(
    "loader,device,module,vulkan,maximum",
    [
        (None, (1, 3), (1, 3), "1.0", "1.0"),
        ((1, 3), (1, 0), (1, 3), "1.0", "1.0"),
        ((1, 1), (1, 3), (1, 5), "1.1", "1.3"),
        ((1, 4), (1, 2), (1, 6), "1.2", "1.5"),
    ],
)
def test_a_module_of_a_later_spirv_version_is_refused(
    loader, device, module, vulkan, maximum
):
    with pytest.raises(RuntimeAdapterSetupError, match="needs a newer") as refusal:
        _create_device(_vulkan(loader, device), _module(*module))

    assert refusal.value.details == {
        "target": "vulkan",
        "reasonKind": "spirv-version-unsupported",
        "spirvVersion": "{}.{}".format(*module),
        "vulkanVersion": vulkan,
        "maximumSpirvVersion": maximum,
    }
