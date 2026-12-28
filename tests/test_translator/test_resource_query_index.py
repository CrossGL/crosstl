"""Resource metadata propagation shared by CUDA and HIP."""

import pytest

from crosstl.translator.codegen.cuda_codegen import CudaCodeGen
from crosstl.translator.codegen.hip_codegen import HipCodeGen
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser


def parse(source):
    return Parser(Lexer(source).tokens).parse()


@pytest.mark.parametrize("generator", [CudaCodeGen, HipCodeGen])
def test_queries_through_a_cycle_and_reordered_parameters(generator):
    # A recursive call graph is legal input to the analysis, independently of whether the target
    # can emit recursion. Each formal needs propagation only when first discovered.
    program = parse("""
        shader Queries {
            sampler2d tex;
            StructuredBuffer<int> values;
            void leaf(sampler2d image, StructuredBuffer<int> data) {
                int n = textureQueryLevels(image);
                uint count = buffer_dimensions(data);
                outer(data, image);
            }
            void outer(StructuredBuffer<int> src, sampler2d inputTex) {
                leaf(inputTex, src);
            }
            void start() { outer(values, tex); }
        }
    """)
    gen = generator()
    index = gen.query_index(program)
    assert gen.collect_resource_query_requirements(program, index=index) == (
        {"tex"},
        {"leaf": {"image"}, "outer": {"inputTex"}},
    )
    assert gen.collect_structured_buffer_length_requirements(program, index=index) == (
        {"values"},
        {"leaf": {"data"}, "outer": {"src"}},
    )


@pytest.mark.parametrize("generator", [CudaCodeGen, HipCodeGen])
def test_generation_traverses_the_program_once_and_refreshes_metadata(
    generator, monkeypatch
):
    gen = generator()
    original = gen.query_walk_nodes
    programs = [
        parse("""
            shader WithQueries {
                sampler2d image;
                void use(sampler2d tex) { int count = textureQueryLevels(tex); }
                compute { void main() { use(image); } }
            }
        """),
        parse("""
            shader NoQueries {
                void use(int n) {}
                compute { void main() { use(1); } }
            }
        """),
    ]
    walks = []

    def count_walks(root):
        if any(root is program for program in programs):
            walks.append(root)
        yield from original(root)

    monkeypatch.setattr(gen, "query_walk_nodes", count_walks)
    gen.generate(programs[0])
    assert gen.query_resource_names == {"image"}
    assert gen.query_metadata_function_params == {"use": {"tex"}}
    gen.generate(programs[1])
    assert not gen.query_resource_names and not gen.query_metadata_function_params
    assert walks == programs


@pytest.mark.parametrize("generator", [CudaCodeGen, HipCodeGen])
def test_index_keeps_overloads_and_resolves_the_last_declaration(generator):
    program = parse("""
        shader Overloads {
            void helper(int n) {}
            void helper(float f) {}
            void another() {}
        }
    """)
    index = generator().query_index(program)
    assert index.overloaded == {"helper"}
    assert len(index.functions) == 3
    assert index.by_name["helper"] is index.functions[1]
    assert index.parameters["helper"] == {"f"}
