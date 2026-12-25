from typing import List

from crosstl.translator.codegen.rust_codegen import RustCodeGen
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser


def generate_rust(code: str) -> str:
    tokens: List = Lexer(code).get_tokens()
    ast = Parser(tokens).parse()
    return RustCodeGen().generate(ast)


def test_empty_brace_initializer_of_struct_uses_default():
    code = """
    shader EmptyBrace {
        struct Pair {
            float a;
            float b;
        };

        compute {
            void main() {
                Pair p = {};
            }
        }
    }
    """

    generated_code = generate_rust(code)

    assert "let p: Pair = Default::default();" in generated_code
    assert "= [];" not in generated_code
