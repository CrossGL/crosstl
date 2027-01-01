"""Inspect tessellation domain positions before clipping.

One control invocation writes all patch levels. In the triangle fixture they round up to one segment
under equal spacing, but their original fractions remain visible to the evaluation shader. A geometry
reader records all three positions of a triangle or point set, or two ordered primitive signatures
for a quad or isoline patch. Fractional spacing needs two rows per patch for all six or
seven triangles. Any untouched pixels serve as guards.
"""

VERTEX = """#version 450
layout(location = 0) out vec4 supplied;
void main() {
    float i = float(gl_VertexIndex + 1);
    supplied = vec4(i, i*i, 13.0 - 2.0*i, 1.0 + i*i*i);
    gl_Position = vec4(0.0, 0.0, 0.5, 1.0);
}
"""


# The control shader doubles its input. Supply half the fractional
# reader's basis, keeping every patch distinct even at the centroid.
EVEN_CONTROL_VERTEX = """#version 450
layout(location = 0) out vec4 supplied;
void main() {
    const vec4 basis[3] = vec4[3](vec4(0.25, 0, 0, 1), vec4(0, 0.125, 0, 0), vec4(0, 0, 0.0625, 0));
    supplied = float(3 * (gl_VertexIndex / 3) + 1) * basis[gl_VertexIndex % 3];
    gl_Position = vec4(0.0, 0.0, 0.5, 1.0);
}
"""


# Three distinct outer levels clamp to one (odd) or two (even). The
# inner level rounds up to three (odd) or stays at two (even). Cull the
# last two patches with a zero outer level so both fit the 4x4 image.
# Disjoint lanes and power-of-two scales preserve every coordinate.
FRACTIONAL_CONTROL_BODY = """layout(vertices = 3) out;
layout(location = 0) in vec4 supplied[];
layout(location = 0) out vec4 position[];
void main() {
    const vec4 points[3] = vec4[3](vec4(0.5, 0, 0, 2), vec4(0, 0.25, 0, 0), vec4(0, 0, 0.125, 0));
    float scale = supplied[0].x;
    position[gl_InvocationID] = scale * points[gl_InvocationID];
    if (gl_InvocationID == 0) {
        gl_TessLevelOuter[0] = scale <= 4.0 ? 0.25 : 0.0;
        gl_TessLevelOuter[1] = 0.5;
        gl_TessLevelOuter[2] = 1.0;
        gl_TessLevelOuter[3] = 0.125;
        gl_TessLevelInner[0] = 2.0;
        gl_TessLevelInner[1] = 0.875;
    }
}
"""


def control(
    *,
    hull_modes=False,
    domain="triangles",
    single_first=False,
    patch_input=False,
    fractional=False,
):
    """HLSL and Slang specify partitioning and triangle winding on the hull stage."""
    if fractional:
        if domain != "triangles" or hull_modes or single_first or patch_input:
            raise ValueError("Fractional spacing requires a plain triangle patch")
        return "#version 450\n" + FRACTIONAL_CONTROL_BODY
    # Supply SpacingEqual (1) and VertexOrderCcw (5) on the fixture only.
    layouts = (
        """#extension GL_EXT_spirv_intrinsics : require
spirv_execution_mode(1);
spirv_execution_mode(5);
"""
        if hull_modes
        else ""
    )
    if single_first and domain != "isolines":
        raise ValueError("Only isolines can vary line count")
    if patch_input and domain != "triangles":
        raise ValueError("Patch input requires three triangle control points")
    if domain != "triangles":
        # Two lines on every patch cannot expose a shader that exchanges
        # their Y coordinates because the reader slots them by their values.
        lines = "(i == 1.0 ? 1.0 : 2.0)" if single_first else "2.0"
        corners = {"quads": 4, "isolines": 2}[domain]
        # Always read the first of the three supplied points. A fourth quad
        # corner is generated here, never loaded from the preceding stage.
        return f"""#version 450
{layouts}layout(vertices = {corners}) out;
layout(location = 0) in vec4 supplied[];
layout(location = 0) out vec4 position[];
void main() {{
    float i = supplied[0].x + float(gl_InvocationID);
    position[gl_InvocationID] = vec4(i, i*i, 37.0 - 2.0*i, 1.0 + i*i*i);
    if (gl_InvocationID == 0) {{
        gl_TessLevelOuter[0] = {lines if domain == "isolines" else 1.0};
        gl_TessLevelOuter[1] = 1.0;
        gl_TessLevelOuter[2] = 1.0;
        gl_TessLevelOuter[3] = 1.0;
        gl_TessLevelInner[0] = 1.0;
        gl_TessLevelInner[1] = 1.0;
    }}
}}
"""
    # Keep both terms positive at the zero corner. Each patch has a
    # different shared vector that cannot be any of its control points.
    # DXC assigns the shared input the first location. Match its actual
    # domain interface without changing either submitted evaluation shader.
    position = 1 if patch_input and hull_modes else 0
    declaration = (
        f"layout(location = {1 - position}) patch out vec4 extra;\n"
        if patch_input
        else ""
    )
    bias = " + vec4(0, 0, 32, 0)" if patch_input else ""
    extra = (
        "extra = supplied[1] + vec4(19, 37, 71, 107);\n        " if patch_input else ""
    )
    return f"""#version 450
{layouts}layout(vertices = 3) out;
layout(location = 0) in vec4 supplied[];
layout(location = {position}) out vec4 position[];
{declaration}void main() {{
    position[gl_InvocationID] = supplied[gl_InvocationID]{bias};
    if (gl_InvocationID == 0) {{
        {extra}gl_TessLevelOuter[0] = 0.25;
        gl_TessLevelOuter[1] = 0.5;
        gl_TessLevelOuter[2] = 1.0;
        gl_TessLevelOuter[3] = 0.125;
        gl_TessLevelInner[0] = 0.75;
        gl_TessLevelInner[1] = 0.875;
    }}
}}
"""


def reader(
    block_members,
    *,
    domain="triangles",
    points=False,
    fractional=False,
    control=False,
    first_patch=0,
):
    """Match the complete output block of the validated shader (VUID 08746)."""
    declaration = {
        0: "in gl_PerVertex { vec4 gl_Position; } gl_in[];",
        3: (
            "in gl_PerVertex { vec4 gl_Position; float gl_PointSize; float gl_ClipDistance[1]; } gl_in[];"
        ),
        4: "",
    }[block_members]
    if first_patch and not (fractional and control and first_patch == 2):
        raise ValueError("Only even control spacing needs a second pair of patches")
    if fractional:
        if points or domain != "triangles":
            raise ValueError("Fractional spacing requires a triangle patch")
        return _fractional_reader(declaration, first_patch if control else None)
    if points:
        if domain != "triangles":
            raise ValueError("The point fixture requires a triangular patch")
        coordinate = "(captured.x * 0.5)" if control else "captured.x"
        # Point order is not observable. The fixture's first component gives
        # each corner a distinct slot. Invalid values hit the guard.
        return f"""#version 450
layout(points) in;
layout(points, max_vertices = 1) out;
{declaration}
out gl_PerVertex {{ vec4 gl_Position; }};
layout(location = 0) flat out vec4 captured;
void main() {{
    captured = gl_in[0].gl_Position;
    float start = float(gl_PrimitiveIDIn * 3 + 1);
    int slot = {coordinate} == start ? 0 : {coordinate} == start + 1.0 ? 1 :
               {coordinate} == start + 2.0 ? 2 : 3;
    gl_Position = vec4(0.5*float(slot)-0.75, 0.5*float(gl_PrimitiveIDIn)-0.75, 0.5, 1.0);
    EmitVertex();
    EndPrimitive();
}}
"""
    if domain != "triangles":
        return _domain_reader(domain, declaration)
    return f"""#version 450
layout(triangles) in;
layout(points, max_vertices = 3) out;
{declaration}
out gl_PerVertex {{ vec4 gl_Position; }};
layout(location = 0) flat out vec4 captured;
void main() {{
    for (int i = 0; i < 3; ++i) {{
        captured = gl_in[i].gl_Position;
        gl_Position = vec4(0.5*float(i)-0.75, 0.5*float(gl_PrimitiveIDIn)-0.75, 0.5, 1.0);
        EmitVertex();
        EndPrimitive();
    }}
}}
"""


def _fractional_reader(declaration, first_patch):
    """Encode all four lanes of each observed position before clipping.

    lavapipe represents barycentrics on a 16-bit fractional grid. For even
    spacing the inner point is at the centroid. Odd spacing at level two
    places the inner triangle halfway from the boundary to the level-three
    inset of 2/9. Reject unfamiliar precision instead of rounding readback.
    """
    patch = "gl_PrimitiveIDIn"
    select = ""
    if first_patch is not None:
        # A control probe owns all four patches. Observe a pair per draw,
        # keeping the original patch ID in the signature and scale.
        select = f"    if ({patch} < {first_patch} || {patch} >= {first_patch + 2}) return;\n"
        patch = f"({patch} - {first_patch})"
    return f"""#version 450
layout(triangles) in;
layout(points, max_vertices = 1) out;
{declaration}
out gl_PerVertex {{ vec4 gl_Position; }};
layout(location = 0) flat out vec4 captured;
int corner(vec4 value) {{
    const float third = 21845.0 / 65536.0;
    const float inset = 7282.0 / 65536.0;
    const float outer = 1.0 - 2.0 * inset;
    const vec3 coords[10] = vec3[10](
        vec3(1, 0, 0), vec3(0, 1, 0), vec3(0, 0, 1),
        vec3(0.5, 0.5, 0), vec3(0, 0.5, 0.5), vec3(0.5, 0, 0.5),
        vec3(third, third, 1.0 - 2.0 * third),
        vec3(outer, inset, inset), vec3(inset, outer, inset), vec3(inset, inset, outer));
    float scale = float(3 * gl_PrimitiveIDIn + 1);
    for (int i = 0; i < 10; ++i) {{
        vec4 expected = scale * coords[i].xyzx * vec4(0.5, 0.25, 0.125, 2.0);
        if (floatBitsToUint(value) == floatBitsToUint(expected)) return i;
    }}
    return -1;
}}
int slot(ivec3 ids) {{
    int a = min(ids.x, min(ids.y, ids.z));
    int c = max(ids.x, max(ids.y, ids.z));
    int b = ids.x + ids.y + ids.z - a - c;
    if (a < 0) return 7;
    // Even fan: vertex, midpoint and center. Each midpoint occurs twice.
    if (c == 6) return a + 3 == b ? a : b;
    // Odd: one distinct outer or inner vertex, or the inner triangle.
    if (c < 7) return 7;
    if (a >= 7) return 6;
    return b >= 7 ? a : c - 4;
}}
void main() {{
{select}    ivec3 ids = ivec3(corner(gl_in[0].gl_Position), corner(gl_in[1].gl_Position),
                      corner(gl_in[2].gl_Position));
    int index = slot(ids);
    int row = 2 * {patch} + index / 4;
    captured = vec4(ids, gl_PrimitiveIDIn);
    gl_Position = vec4(0.5*float(index % 4)-0.75, 0.5*float(row)-0.75, 0.5, 1.0);
    EmitVertex();
    EndPrimitive();
}}
"""


def fractional_expected(*, even, clockwise=False, first_patch=0):
    """Check both complete patches and every guard pixel."""
    x, y, z, xy, yz, zx, center, ix, iy, iz = range(10)
    # In slot order, preserving lavapipe's first vertex and winding.
    triangles = (
        [
            (x, center, xy),
            (y, center, yz),
            (z, center, zx),
            (xy, center, y),
            (yz, center, z),
            (zx, center, x),
        ]
        if even
        else [
            (ix, iy, x),
            (iy, iz, y),
            (iz, ix, z),
            (ix, x, z),
            (iy, y, x),
            (iz, z, y),
            (iy, ix, iz),
        ]
    )
    if clockwise:
        triangles = [(a, c, b) for a, b, c in triangles]
    pixels = []
    for patch in range(first_patch, first_patch + 2):
        pixels.extend((*triangle, patch) for triangle in triangles)
        pixels.extend([(-11, -12, -13, -14)] * (8 - len(triangles)))
    return [word for pixel in pixels for word in pixel]


def _domain_reader(domain, declaration):
    """Encode each complete observed position by a corner number, preserving primitive order.

    A quad has four possible corners. The three numbers sum to six minus
    the missing corner, so its two triangles always use distinct pixels.
    Two one-segment isolines have constant Y coordinates of 0 and 1/2.
    """
    if domain not in ("quads", "isolines"):
        raise ValueError("Unknown patch domain")
    quad = domain == "quads"
    return f"""#version 450
layout({"triangles" if quad else "lines"}) in;
layout(points, max_vertices = 1) out;
{declaration}
out gl_PerVertex {{ vec4 gl_Position; }};
layout(location = 0) flat out vec4 captured;
vec4 basis(float n) {{
    return vec4(n, n*n, 37.0 - 2.0*n, 1.0 + n*n*n);
}}
int corner(vec4 position) {{
    float start = float(3 * gl_PrimitiveIDIn + 1);
    vec4 a = basis(start);
    vec4 b = {"basis(start + 3.0)" if quad else "0.5 * basis(start + 1.0)"};
    uvec4 bits = floatBitsToUint(position);
    if (bits == uvec4(0u)) return 0;
    if (bits == floatBitsToUint(a)) return 1;
    if (bits == floatBitsToUint(b)) return 2;
    if (bits == floatBitsToUint(a+b)) return 3;
    return -17;
}}
void main() {{
    int x = corner(gl_in[0].gl_Position);
    int y = corner(gl_in[1].gl_Position);
    int z = {"corner(gl_in[2].gl_Position)" if quad else "-1"};
    int slot = {"clamp(6 - x - y - z, 0, 3)" if quad else "x + y == 5 ? 1 : 0"};
    captured = vec4(x, y, z, gl_PrimitiveIDIn);
    gl_Position = vec4(0.5*float(slot)-0.75, 0.5*float(gl_PrimitiveIDIn)-0.75, 0.5, 1.0);
    EmitVertex();
    EndPrimitive();
}}
"""


def _point(i):
    return i, i * i, 13 - 2 * i, 1 + i**3


def expected(
    *,
    levels=False,
    patch_input=False,
    clockwise=False,
    domain="triangles",
    points=False,
    single_first=False,
):
    """Predict lavapipe's ordered corners, patch IDs and guards."""
    if single_first and domain != "isolines":
        raise ValueError("Only isolines can vary line count")
    if patch_input and (domain != "triangles" or levels or clockwise or points):
        raise ValueError(
            "Patch input requires counterclockwise, equal-spaced triangles"
        )
    if points and (domain != "triangles" or levels or clockwise):
        raise ValueError("The point fixture requires the standard triangle patch")
    if domain != "triangles":
        guard = (-11, -12, -13, -14)
        rows = []
        for patch in range(4):
            if domain == "quads":
                rows.extend(((1, 2, 3, patch), guard, guard, (0, 2, 1, patch)))
            elif domain == "isolines":
                second = guard if single_first and patch == 0 else (2, 3, -1, patch)
                rows.extend(((0, 1, -1, patch), second, guard, guard))
            else:
                raise ValueError("Unknown patch domain")
        return [word for pixel in rows for word in pixel]
    pixels = []
    for start in range(1, 13, 3):
        a, b, c = (_point(i) for i in range(start, start + 3))
        if patch_input:
            # X selects the first corner, Y the per-patch value and Z neither.
            a = (a[0], a[1], a[2] + 32, a[3])
            b = tuple(value + offset for value, offset in zip(b, (19, 37, 71, 107)))
            c = (0, 0, 0, 0)
        if levels:
            base = tuple(x * 0.25 + y * 0.75 for x, y in zip(a, b))
            a, b, c = base, base, tuple(x + y for x, y in zip(base, c))
        if points:
            pixels.extend((a, b, c))
        else:
            pixels.extend((b, c, a) if clockwise else (b, a, c))
        pixels.append((-11, -12, -13, -14))
    return [word for pixel in pixels for word in pixel]


def evaluation(*, patch_output, clockwise=False, patch_first=False):
    """Expose all three positions, poisoning the frame on bad patch constants.

    An outer or inner level of 1/2 also yields a single triangle. Check the
    original levels independently of the number of generated primitives.
    The optional shared vector must match the unscaled first control point.
    """
    if patch_first and not patch_output:
        raise ValueError("A patch output must occupy location zero")
    position, extra = (1, 0) if patch_first else (0, 1)
    declaration = (
        f"layout(location = {extra}) patch in vec4 extra;" if patch_output else ""
    )
    check = (
        "if (floatBitsToUint(extra) != floatBitsToUint(position[0] * 0.5)) gl_Position = vec4(-22.0);"
        if patch_output
        else ""
    )
    return f"""#version 450
layout(triangles, equal_spacing, {"cw" if clockwise else "ccw"}) in;
layout(location = {position}) in vec4 position[];
{declaration}
void main() {{
    gl_Position = position[0] * gl_TessCoord.x + position[1] * gl_TessCoord.y
                + position[2] * gl_TessCoord.z;
    vec4 levels = vec4(gl_TessLevelOuter[0], gl_TessLevelOuter[1],
                       gl_TessLevelOuter[2], gl_TessLevelInner[0]);
    if (floatBitsToUint(levels) != floatBitsToUint(vec4(1.0))) gl_Position = vec4(-21.0);
    {check}
}}
"""


# Hand-written SPIR-V equivalent of evaluation(patch_output=False) with
# a Position-only output block for reader(0). Vulkan allows either stage
# to specify order and spacing. Leave each mode under test exclusively
# to the control shader. glslang would supply defaults if left implicit.
_CONTROL_OBSERVER = """OpCapability Tessellation
OpMemoryModel Logical GLSL450
OpEntryPoint TessellationEvaluation %main "main" %positions %coord %outer %inner %out
OpExecutionMode %main Triangles
{modes}OpDecorate %positions Location 0
OpDecorate %coord BuiltIn TessCoord
OpDecorate %outer BuiltIn TessLevelOuter
OpDecorate %outer Patch
OpDecorate %inner BuiltIn TessLevelInner
OpDecorate %inner Patch
OpMemberDecorate %vertex 0 BuiltIn Position
OpDecorate %vertex Block
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%vec3 = OpTypeVector %float 3
%vec4 = OpTypeVector %float 4
%bool = OpTypeBool
%bool4 = OpTypeVector %bool 4
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%three = OpConstant %uint 3
%four = OpConstant %uint 4
%level = OpConstant %float 1
%error = OpConstant %float -21
%levels = OpConstantComposite %vec4 %level %level %level %level
%errors = OpConstantComposite %vec4 %error %error %error %error
%triangle = OpTypeArray %vec4 %three
%outer4 = OpTypeArray %float %four
%inner2 = OpTypeArray %float %two
%vertex = OpTypeStruct %vec4
%inPoints = OpTypePointer Input %triangle
%inCoord = OpTypePointer Input %vec3
%inOuter = OpTypePointer Input %outer4
%inInner = OpTypePointer Input %inner2
%inPoint = OpTypePointer Input %vec4
%inLevel = OpTypePointer Input %float
%outVertex = OpTypePointer Output %vertex
%outPoint = OpTypePointer Output %vec4
%positions = OpVariable %inPoints Input
%coord = OpVariable %inCoord Input
%outer = OpVariable %inOuter Input
%inner = OpVariable %inInner Input
%out = OpVariable %outVertex Output
%main = OpFunction %void None %fn
%entry = OpLabel
%uvw = OpLoad %vec3 %coord
%x = OpCompositeExtract %float %uvw 0
%y = OpCompositeExtract %float %uvw 1
%z = OpCompositeExtract %float %uvw 2
%p0 = OpAccessChain %inPoint %positions %zero
%p1 = OpAccessChain %inPoint %positions %one
%p2 = OpAccessChain %inPoint %positions %two
%a = OpLoad %vec4 %p0
%b = OpLoad %vec4 %p1
%c = OpLoad %vec4 %p2
%ax = OpVectorTimesScalar %vec4 %a %x
%by = OpVectorTimesScalar %vec4 %b %y
%cz = OpVectorTimesScalar %vec4 %c %z
%ab = OpFAdd %vec4 %ax %by
%point = OpFAdd %vec4 %ab %cz
%edge0 = OpAccessChain %inLevel %outer %zero
%edge1 = OpAccessChain %inLevel %outer %one
%edge2 = OpAccessChain %inLevel %outer %two
%centre = OpAccessChain %inLevel %inner %zero
%u = OpLoad %float %edge0
%v = OpLoad %float %edge1
%w = OpLoad %float %edge2
%i = OpLoad %float %centre
%observed = OpCompositeConstruct %vec4 %u %v %w %i
%matches = OpFOrdEqual %bool4 %observed %levels
%valid = OpAll %bool %matches
%mask = OpCompositeConstruct %bool4 %valid %valid %valid %valid
%result = OpSelect %vec4 %mask %point %errors
%position = OpAccessChain %outPoint %out %zero
OpStore %position %result
OpReturn
OpFunctionEnd
"""


WINDING_OBSERVER = _CONTROL_OBSERVER.format(
    modes="OpExecutionMode %main SpacingEqual\n"
)
POINT_OBSERVER = _CONTROL_OBSERVER.format(
    modes="OpExecutionMode %main VertexOrderCcw\n"
)
SPACING_OBSERVER = _CONTROL_OBSERVER.format(modes="")


def control_expected(*, patch_vertices, input_points=3, clockwise=False, points=False):
    """Scale the three active pixels on each row, retaining every guard."""
    if input_points not in (3, 32):
        raise ValueError("Unsupported input patch size")
    scale = input_points if patch_vertices else 2
    order = (1, 2, 0) if clockwise else (1, 0, 2)
    if points:
        order = (0, 1, 2)
    pixels = []
    for patch in range(4):
        start = 1 + input_points * patch
        for offset in order:
            i = start + offset
            pixels.extend(scale * x for x in _point(i))
        pixels.extend((-11, -12, -13, -14))
    return pixels
