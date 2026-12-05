"""The SPIR-V memory barrier that carries a CrossGL ``atomicThreadFence``.

CrossGL's ``atomicThreadFence(flags, order, scope)`` is Metal's ``atomic_thread_fence`` (MSL section 6.15.4): it
orders the calling thread's accesses to the memory ``flags`` names (``mem_device``, ``mem_threadgroup``,
``mem_texture``, ``mem_threadgroup_imageblock``, ``mem_object_data`` or ``mem_none``) with ``order`` for the threads
of ``scope``. The Metal importer writes one before and after each atomic function that is sequentially consistent
over all memory, so a Metal ``atomic_fetch_add`` reaches CrossGL as a relaxed ``atomicAdd`` between two
``atomicThreadFence(mem_device | mem_threadgroup | mem_threadgroup_imageblock | mem_texture | mem_object_data,
memory_order_seq_cst, thread_scope_device)``.

SPIR-V has the fence itself: ``OpMemoryBarrier Memory Semantics`` orders the invocation's memory accesses of the
storage classes the semantics name, as seen by the invocations of the ``Memory`` scope (SPIR-V 1.6 section 3.32.20).
The fence becomes one ``OpMemoryBarrier``:

* the order: ``memory_order_acquire`` is ``Acquire``, ``memory_order_release`` ``Release`` and
  ``memory_order_acq_rel`` ``AcquireRelease``. ``memory_order_seq_cst`` is ``AcquireRelease`` too, the semantics
  Vulkan gives a sequentially consistent barrier ("SequentiallyConsistent is treated as AcquireRelease", Vulkan
  specification, appendix "Memory Model"), and the one glslang writes for GLSL's ``memoryBarrier()``.
  ``memory_order_relaxed`` orders nothing, so a relaxed fence writes no instruction;
* the memory: ``mem_device`` is buffer memory, ``UniformMemory`` (which covers the ``Uniform`` and
  ``StorageBuffer`` storage classes), and ``mem_texture`` is ``ImageMemory``. ``mem_threadgroup`` is
  ``WorkgroupMemory`` in the stages that have workgroups (compute, mesh and task); other stages have no workgroup
  memory to order. ``mem_threadgroup_imageblock`` names no memory SPIR-V has, and a program with imageblocks does not
  reach SPIR-V output. ``mem_object_data`` is the task payload of a mesh pipeline, which no memory semantics of
  SPV_EXT_mesh_shader is specified to order, so a fence on it in a mesh or task shader is refused; other stages have
  no object data. A fence that names no memory left to order writes no instruction;
* the scope: ``thread_scope_device`` is ``Device``; ``thread_scope_threadgroup`` is ``Workgroup`` in the stages that
  have workgroups and ``Device``, the next wider scope, elsewhere; ``thread_scope_simdgroup`` and
  ``thread_scope_thread`` are ``Subgroup``, which holds the threads of either. A Vulkan memory scope is ``Device`` at
  most, with no scope toward the host or other devices (``CrossDevice`` is not a Vulkan scope, Vulkan specification,
  appendix "Shader Scope"), so ``thread_scope_system`` is refused.

A fence in a helper that stages of different kinds call is placed as in a stage without workgroups.
"""

from __future__ import annotations

__all__ = ["SpirvAtomicFenceMixin"]

_ORDER_SEMANTICS = {
    "memory_order_acquire": "Acquire",
    "memory_order_release": "Release",
    "memory_order_acq_rel": "AcquireRelease",
    "memory_order_seq_cst": "AcquireRelease",
}
_SUBGROUP_SCOPES = frozenset({"thread_scope_thread", "thread_scope_simdgroup"})
_MESH_EXECUTION_MODELS = frozenset({"MeshEXT", "TaskEXT", "MeshNV", "TaskNV"})


class SpirvAtomicFenceMixin:
    """``atomicThreadFence`` lowering of ``VulkanSPIRVCodeGen``.

    It relies on the host class's ``atomic_fence_contract`` (operand checks), ``atomic_fence_contract_error``,
    ``can_emit_workgroup_synchronization``, ``current_synchronization_execution_models``,
    ``spirv_scope_constant``, ``spirv_memory_semantics_constant``, ``register_constant``,
    ``register_primitive_type`` and ``emit``.
    """

    def lower_atomic_thread_fence(self, call_node):
        flags, order, scope, args = self.atomic_fence_contract(call_node)
        source_location = getattr(call_node, "source_location", None)
        if scope == "thread_scope_system":
            raise self.atomic_fence_contract_error(
                "unsupported-system-thread-scope",
                args,
                source_location=source_location,
            )
        workgroups = self.can_emit_workgroup_synchronization()
        if "mem_object_data" in flags and (
            self.current_synchronization_execution_models() & _MESH_EXECUTION_MODELS
        ):
            raise self.atomic_fence_contract_error(
                "unsupported-object-data-memory",
                args,
                source_location=source_location,
            )
        memory = []
        if "mem_device" in flags:
            memory.append("UniformMemory")
        if "mem_threadgroup" in flags and workgroups:
            memory.append("WorkgroupMemory")
        if "mem_texture" in flags:
            memory.append("ImageMemory")
        order_semantics = _ORDER_SEMANTICS.get(order)
        if order_semantics is not None and memory:
            if scope in _SUBGROUP_SCOPES:
                memory_scope = "Subgroup"
            elif scope == "thread_scope_threadgroup" and workgroups:
                memory_scope = "Workgroup"
            else:
                memory_scope = "Device"
            scope_id = self.spirv_scope_constant(memory_scope)
            semantics_id = self.spirv_memory_semantics_constant(
                order_semantics, *memory
            )
            self.emit(f"OpMemoryBarrier %{scope_id.id} %{semantics_id.id}")
        return self.register_constant(0, self.register_primitive_type("int"))
