"""Compare the two WebGL views with one GL_OVR_multiview2 draw on llvmpipe."""

import ctypes as ct

from . import gles_samples, gles_views, webgl

_U, _I, _P = ct.c_uint, ct.c_int, ct.c_void_p


def unavailable(gl):
    """Check the actual context before offering a multiview shader to its linker."""
    try:
        string = gl("glGetStringi", ct.c_char_p, _U, _U)
        count = gles_samples._integer(gl, 0x821D)  # GL_NUM_EXTENSIONS
        extensions = {string(0x1F03, i) for i in range(count)}
        for name in (b"GL_OVR_multiview2", b"GL_OVR_multiview"):
            if name not in extensions:
                return f"{name.decode()} is unavailable"
        if gles_samples._integer(gl, 0x9631) < 2:  # GL_MAX_VIEWS_OVR
            return "GL_OVR_multiview2 requires two views"
    except (OSError, RuntimeError) as error:
        return f"cannot verify GL_OVR_multiview2: {error}"
    return None


def _attachment(gl):
    """Check the view count and base layer independently of the two shaders."""
    get = gl("glGetFramebufferAttachmentParameteriv", None, _U, _U, _U, _P)
    for key, expected in ((0x9630, 2), (0x9632, 1)):
        value = _I()
        get(0x8D40, 0x8CE0, key, ct.byref(value))
        if value.value != expected:
            return False
    return True


def draw(driver, context, vertex, vao, stack, own):
    from . import webgl_pair_draw as host

    gl = driver._gl
    texture, _ = gles_views.targets(driver, stack)
    clear = gl("glClearBufferfv", None, _U, _I, _P)
    colors = [(-1.0, -2.0, -3.0, -4.0 - layer) for layer in range(gles_views.LAYERS)]
    context.viewport = (0, 0, 4, 4)

    def read(array):
        for layer, color in enumerate(colors):
            gles_views.select(gl, texture, layer)
            clear(0x1800, 0, (ct.c_float * 4)(*color))
        gles_views.attach(gl, texture, "view-index")
        if not _attachment(gl):
            raise RuntimeError("expected two views starting at layer one")
        array.render(vertices=3)
        values = []
        for layer, color in enumerate(colors):
            gles_views.select(gl, texture, layer)
            pixels = host._pixels(gl, color)
            if layer in (1, 2):
                values.extend(pixels)
            elif pixels != list(color) * 16:
                raise RuntimeError("unexpected pixels on a guard layer")
        return values

    fragment = host._control(vertex.splitlines()[0], "view-index")
    control = own(context.program(vertex_shader=vertex, fragment_shader=fragment))
    if read(own(context.vertex_array(control, []))) != list(
        webgl._pixels("view-index")
    ):
        return {"unrun": "inconclusive GL_OVR_multiview2 control"}
    return {"values": read(vao), "multiview": True}
