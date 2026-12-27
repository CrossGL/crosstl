"""How OpenCL C stores the element of a kernel buffer, for the ``@buffer_layout`` its importer writes.

Every vector is aligned to its size, and a three-component vector is stored as four (OpenCL C 3.0 sections 6.3.5 and
6.11.1). A member of 8 or 16 components is a structure of two halves in CrossGL, whose alignment is that of a quarter:
the record keeps the vector's alignment beside the member.
"""

import re

from crosstl.backend.CUDA.buffer_layout_import import (
    EmittedBufferLayouts,
    MemberPlacement,
    RecordAttributes,
)

from .wide_vector_functions import SCALAR_BYTES

_WIDE_VECTOR = re.compile(rf"cgl_({'|'.join(SCALAR_BYTES)})(8|16)")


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
        wide = _WIDE_VECTOR.fullmatch(self.normalize_opencl_sizeof_type_name(spelled))
        return MemberPlacement(
            SCALAR_BYTES[wide.group(1)] * int(wide.group(2)) if wide else 0,
            RecordAttributes.read(getattr(member, "attributes", None)),
        )
