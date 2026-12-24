"""How OpenCL C stores the element of a kernel buffer, for the ``@buffer_layout`` its importer writes.

Every vector is aligned to its size, and a three-component vector is stored as four (OpenCL C 3.0 sections 6.3.5 and
6.11.1). CrossGL has no 8- or 16-component vector, so a member of such a type is an array there, whose alignment is
its scalar's: the record keeps the vector's alignment beside the member.
"""

import re

from crosstl.backend.CUDA.buffer_layout_import import (
    EmittedBufferLayouts,
    MemberPlacement,
    RecordAttributes,
)

_WIDE_VECTOR = re.compile(r"^array<[iuf](8|16|32|64), (8|16)>")


def vector_bytes(scalar_bytes, lanes):
    """The size of an OpenCL C vector, whose third component comes with a fourth of padding."""
    return scalar_bytes * (4 if lanes == 3 else lanes)


class OpenCLBufferLayoutMixin:
    """The kernel buffer layouts of ``OpenCLToCrossGLConverter``."""

    def new_buffer_layouts(self):
        return EmittedBufferLayouts("OpenCL", rules="opencl")

    def record_member_placement(self, member):
        spelled = self.resolve_opencl_type_alias_chain(
            self.opencl_sizeof_type_parts(getattr(member, "vtype", ""))[0]
        )
        mapped = self.OPENCL_VECTOR_TYPE_MAPPING.get(
            self.normalize_opencl_sizeof_type_name(spelled), ""
        )
        wide = _WIDE_VECTOR.match(mapped)
        return MemberPlacement(
            int(wide.group(1)) // 8 * int(wide.group(2)) if wide else 0,
            RecordAttributes.read(getattr(member, "attributes", None)),
        )
