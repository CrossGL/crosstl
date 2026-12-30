"""Do not narrow an index with a proof for another storage or another render."""

import gc
import weakref

import pytest

from crosstl.translator import parse
from crosstl.translator.ast import ArrayAccessNode, IdentifierNode
from crosstl.translator.codegen import glsl_affine_relations as affine
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen, OpenGLIndexTypeError
from tests.test_translator.test_metal_builtin_ownership import _compile


def _shader(reads):
    return parse("""shader Strides {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            void main(StructuredBuffer<float> source @buffer(0),
                      StructuredBuffer<float> other @buffer(1),
                      RWStructuredBuffer<float> result @buffer(2),
                      uvec3 gid @gl_WorkGroupID) {
                uint64 step = uint64(32);
                uint64 offset = uint64(gid.x) * step;
                if (gid.y < 64u) { result[gid.y] = READS; }
            }
        }
    }""".replace("READS", reads))


def _generator(*buffers):
    return GLSLCodeGen().set_index_range_assertions(
        [
            {"expression": "gid.x", "indexed": name, "minimum": 0, "maximum": 63}
            for name in buffers
        ]
    )


@pytest.mark.parametrize("first, second", [("source", "other"), ("other", "source")])
@pytest.mark.parametrize("shared_read", [False, True])
def test_each_read_needs_its_own_storage_proof(first, second, shared_read):
    shader = _shader(f"{first}[offset] + {second}[offset]")
    if shared_read:
        reads = {
            node.array.name: node
            for node in shader.walk()
            if isinstance(node, ArrayAccessNode)
        }
        reads[second].index = reads[second].index_expr = reads[first].index

    generator = _generator("source")
    with pytest.raises(
        OpenGLIndexTypeError, match="'other': index range out of target range"
    ):
        generator.generate(shader)
    assert generator.generate(_shader("source[offset]")) == _generator(
        "source"
    ).generate(_shader("source[offset]"))
    with pytest.raises(
        OpenGLIndexTypeError, match="'other': index range out of target range"
    ):
        generator.generate(_shader("other[offset]"))


def test_checked_shared_offset_compiles_for_both_buffers(tmp_path):
    code = _generator("source", "other").generate(
        _shader("source[offset] + other[offset]")
    )
    assert "source[uint(offset)]" in code and "other[uint(offset)]" in code
    _compile(code, "opengl", tmp_path)


def test_interval_refinement_can_change_an_existing_mapping():
    program = parse("""shader Bounds {
        void run(uint n) { uint copy = n; uint y = copy; }
    }""")
    function = program.functions[0]
    read = function.body.statements[1].initial_value
    generator = GLSLCodeGen()
    facts = {"n": (0, 3)}

    def bounds():
        return affine.related_local_interval(generator, function, read, facts)

    assert bounds() == (0, 3)
    facts["n"] = (8, 11)
    assert bounds() == (8, 11)
    with affine.affine_relation_scope(generator):
        assert bounds() == (8, 11)
        facts["n"] = (19, 31)
        assert bounds() == (19, 31)


def test_a_failed_function_cannot_lend_its_assertions_to_the_next_consumer():
    generator = GLSLCodeGen().set_index_range_assertions(
        [{"expression": "n", "function": "main", "minimum": 0, "maximum": 3}]
    )
    with pytest.raises(OpenGLIndexTypeError):
        generator.generate(_shader("other[offset]"))
    assert generator.glsl_index_asserted_range(IdentifierNode("n")) is None


def test_render_releases_the_analysis_after_success_and_refusal(monkeypatch):
    analyses = []
    functions = []
    original = affine._Relations.__init__

    def observe(self, generator, function):
        analyses.append(weakref.ref(self))
        functions.append(weakref.ref(function))
        original(self, generator, function)

    monkeypatch.setattr(affine._Relations, "__init__", observe)
    generator = _generator("source")
    for _ in range(3):
        generator.generate(_shader("source[offset]"))
        with pytest.raises(OpenGLIndexTypeError):
            generator.generate(_shader("other[offset]"))
    generator.generate(
        parse("shader Empty { compute { layout(local_size_x=1) in; void main() {} } }")
    )
    gc.collect()
    assert analyses and all(reference() is None for reference in analyses)
    assert all(reference() is None for reference in functions)
