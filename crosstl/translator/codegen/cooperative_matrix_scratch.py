"""Keep the software MMA exchange within the portable workgroup budget.

The scalar shuffle and the matrix product each end with a workgroup
barrier. Their scratch lifetimes are disjoint, so two floats per lane can
serve both the shuffle and the left operand. Each right pair fits in one
word only when every product takes its right input from the same verified
narrow format. The accumulator and all products remain float32.
"""

from ..ast import ArrayType, ShaderStage
from ..refusals import DirectXRefusal, OpenGLRefusal
from .array_utils import evaluate_literal_int_expression


def exchange_plan(program, right_types):
    """Count the minimum storage of static narrow tiles before target packing."""
    if len(right_types) != 1 or None in right_types:
        return None
    size = 0
    for variable in program.global_variables:
        if not {"threadgroup", "shared", "groupshared", "workgroup"}.intersection(
            variable.qualifiers or ()
        ):
            continue
        tile = variable.var_type
        if isinstance(tile, ArrayType) and getattr(tile.element_type, "name", None) in {
            "float16",
            "bfloat16",
        }:
            count = evaluate_literal_int_expression(tile.size)
            # Require a whole number of words on both targets. In particular,
            # adjacent odd-length GLSL tiles each need their own final word.
            if count is None or count <= 0 or count % 2:
                return None
            size += count * 2
    # A multi-stage program can contain workgroup allocations from separate
    # entries. Their sum cannot prove that this particular entry overflows.
    stages = tuple(program.stages.values())
    single_compute = len(stages) == 1 and stages[0].stage == ShaderStage.COMPUTE
    return next(iter(right_types)), size, single_compute


def compact_kind(generator, *, glsl):
    """Choose the compact exchange only when it can recover an oversized shader."""
    plan = getattr(generator, "software_matrix_exchange", None)
    if plan is None or generator.cooperative_matrix_mma_profile is not None:
        return None
    if glsl:
        count = generator.glsl_software_subgroup_workgroup_invocation_count
        helpers = generator.required_glsl_software_subgroup_helpers
        matrices = sum(
            op[1] == "multiply_accumulate"
            for op in generator.required_glsl_cooperative_matrix_helpers
        )
        if matrices != 1:
            return None
    else:
        if not generator.required_hlsl_cooperative_matrix_mma:
            return None
        count = generator.hlsl_software_subgroup_invocation_count
        helpers = generator.required_hlsl_software_subgroup_helpers
    if not count or helpers != {("WaveShuffleXor", "float")}:
        return None
    kind, size, single_compute = plan
    # Two float2 operands plus one shuffle word per lane become three words.
    limit = 32 * 1024
    if size + 20 * count <= limit:
        return None
    scratch = 12 * count
    if size + scratch <= limit:
        return kind
    if single_compute:
        refusal = OpenGLRefusal if glsl else DirectXRefusal
        raise refusal(
            f"Shared narrow tiles need {size} bytes and the compact software "
            f"matrix exchange needs {scratch} more per workgroup, totaling at "
            f"least {size + scratch} bytes. The portable limit is {limit} bytes."
        )
    return None


def exchange_stores(scratch, kind, *, glsl):
    a, b = scratch
    if not kind:
        return [
            f"    {name}[invocation] = "
            + (
                f"vec2({operand}.elements[0], {operand}.elements[1]);"
                if glsl
                else f"{operand};"
            )
            for name, operand in zip(scratch, ("left", "right"))
        ]
    x, y = (".elements[0]", ".elements[1]") if glsl else (".x", ".y")
    if kind == "float16":
        word = (
            f"packHalf2x16(vec2(right{x}, right{y}))"
            if glsl
            else "f32tof16(right.x) | (f32tof16(right.y) << 16u)"
        )
    else:
        bits = "floatBitsToUint" if glsl else "asuint"
        word = f"({bits}(right{x}) >> 16u) | ({bits}(right{y}) & 0xffff0000u)"
    return [
        f"    {a}[2u * invocation] = left{x};",
        f"    {a}[2u * invocation + 1u] = left{y};",
        f"    {b}[invocation] = {word};",
    ]


def term_factors(prefix, scratch, kind, *, glsl):
    a, b = scratch
    lane_a = f"subgroupBase + ownerLanes[{prefix}A]"
    lane_b = f"subgroupBase + ownerLanes[{prefix}B]"
    i, j = f"ownerElements[{prefix}A]", f"ownerElements[{prefix}B]"
    if not kind:
        return f"{a}[{lane_a}][{i}]", f"{b}[{lane_b}][{j}]"
    left = f"{a}[2u * ({lane_a}) + {i}]"
    word = f"{b}[{lane_b}]"
    if kind == "float16":
        right = (
            f"unpackHalf2x16({word})[{j}]"
            if glsl
            else f"f16tof32({word} >> (16u * {j}))"
        )
    else:
        value = "uintBitsToFloat" if glsl else "asfloat"
        right = f"{value}(({word} >> (16u * {j})) << 16u)"
    return left, right
