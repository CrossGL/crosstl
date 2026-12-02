The CrossGL parser now reads expressions nested up to 256 levels deep and
refuses deeper ones with a syntax error. Before, about 55 nested parentheses
exhausted the Python stack, so a CUDA or HIP kernel with a 120-term sum, which
their importers parenthesize term by term, failed with a `RecursionError` on
every target. Binary operators are parsed by precedence climbing, which takes
half the Python frames per level, and OpenGL and HLSL output no longer walk the
whole program for reference aliases when no function can receive two aliased
references.
