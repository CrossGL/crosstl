"""The multiview view index of imported GLSL.

GLSL has two spellings of the index of the view a multiview draw renders:

- GL_EXT_multiview (Vulkan GLSL and OpenGL SPIR-V) declares ``highp int gl_ViewIndex``, which is also CrossGL's
  name for it (HLSL ``SV_ViewID``, Metal ``amplification_id``).
- GL_OVR_multiview and GL_OVR_multiview2 (OpenGL, OpenGL ES 3.00 and WebGL 2) declare ``uint gl_ViewID_OVR``.

An imported read of ``gl_ViewID_OVR`` therefore becomes ``uint(gl_ViewIndex)``: the CrossGL view index, converted to
the ``uint`` the OVR extensions give it, so every generator sees the one built-in it maps to a system value and the
expression keeps its source type. GL_OVR_multiview's view count, ``layout(num_views = N) in;``, stays a vertex
stage layout qualifier.
"""

from __future__ import annotations

__all__ = ["OVR_VIEW_INDEX", "import_view_index"]

OVR_VIEW_INDEX = "gl_ViewID_OVR"
_CROSSGL_VIEW_INDEX = "gl_ViewIndex"


def import_view_index(name):
    """The CrossGL expression of a read of the GLSL built-in ``name``, or None when it is not a view index."""
    if name == OVR_VIEW_INDEX:
        return f"uint({_CROSSGL_VIEW_INDEX})"
    return None
