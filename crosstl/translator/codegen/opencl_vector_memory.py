"""OpenCL C vector loads and stores, including conversion to and from binary16."""

from ..semantics.opencl_intrinsics import VECTOR_MEMORY
from .opencl_refusals import refuse
from .opencl_types import FLOAT, VOID, value


def lower_vector_memory(gen, name, arguments):
    """Pass the offset in vector units. Keep the scalar pointer and its address space."""
    lanes, half, aligned = VECTOR_MEMORY[name]
    store = name.startswith("vstore")
    if len(arguments) != (3 if store else 2):
        first = "a value, " if store else ""
        refuse(f"function: {name} needs {first}a vector offset and a scalar pointer")
    offset_node, memory = arguments[-2:]
    offset = gen._index(offset_node)
    text, storage = gen.expression(memory)
    stride = 4 if lanes == 3 and aligned else lanes
    if storage.kind == "array" and storage.size is not None:
        index = gen.constant_int(offset_node)
        if storage.size < lanes or (
            index is not None and (index < 0 or index * stride + lanes > storage.size)
        ):
            refuse(f"function: {name} would access beyond the array")
    pointer, address = gen.array_as_pointer(memory, text, storage)
    if (
        address is None
        or address.kind != "pointer"
        or not address.element.is_scalar
        or address.element.is_bool
    ):
        refuse(f"function: {name} requires a pointer to numeric scalars")
    if address.volatile:
        refuse(f"function: {name} would discard volatile memory access")
    element = address.element
    if half and element != value("f", 16):
        refuse(f"function: {name} requires half storage")
    vector = (FLOAT if half else element).with_lanes(lanes)
    if aligned and storage.kind == "array":
        # A local array need only be aligned for half. Use the equivalent scalar-aligned
        # operation on the chosen address, keeping the padded offset for three lanes.
        pointer = f"({pointer} + (size_t)({offset}) * {stride}u)"
        offset = "0"
        name = name.replace("a_half", "_half")
    operands = [offset, pointer]
    if store:
        if address.const or address.space == "__constant":
            refuse(f"function: {name} requires writable memory")
        data, source = gen.expression(arguments[0])
        if source != vector and not (half and source == value("f", 64, lanes)):
            refuse(f"function: {name} requires a matching value in each lane")
        operands.insert(0, data)
    return f"{name}({', '.join(operands)})", VOID if store else vector
