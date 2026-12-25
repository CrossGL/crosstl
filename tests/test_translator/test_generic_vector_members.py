"""``vecN<T>`` members of generic structures, and generic enum instances that only a specialized function names."""

import shutil
import subprocess

import pytest

import crosstl

STRUCTS = """
shader main {
    struct VBox<T> { vec2<T> v; T s; };
    struct IVec<T> { vec3<T> p; vec2<T> q[2]; T s; };
    buffer float* results;
    buffer int* iresults;
    compute {
        @numthreads(1, 1, 1)
        void main() {
            VBox<float> b;
            b.v = vec2(1.0, 2.0);
            b.s = 3.0;
            results[0] = b.v.x + b.v.y + b.s;
            IVec<int> u;
            u.p = ivec3(1, 2, 3);
            u.q[0] = ivec2(4, 5);
            u.s = 6;
            iresults[0] = u.p.x + u.q[0].y + u.s;
        }
    }
}
"""
ENUM = """
shader main {
    generic<T, E> struct Result {
        enum ResultType { Ok(T), Err(E) }
        ResultType variant;
    }
    buffer float* results;
    generic<T> fn wrap(a: T) -> Result<T, int> { Result::Ok(a) }
    compute {
        @numthreads(1, 1, 1)
        void main() {
            let r = wrap<float>(1.0);
            match r {
                Result::Ok(v) => { results[0] = v; },
                Result::Err(e) => { results[0] = 0.0; }
            }
        }
    }
}
"""
STRING_PAYLOAD = """
shader main {
    enum ShaderError { TextureError(str), InvalidState }
    buffer float* results;
    compute {
        @numthreads(1, 1, 1)
        void main() {
            ShaderError e = ShaderError::InvalidState;
            match e {
                ShaderError::InvalidState => { results[0] = 1.0; },
                _ => { results[0] = 0.0; }
            }
        }
    }
}
"""
SLANGC = "slangc out.slang -target spirv -stage compute -entry main -o out.spv"


def _translate(tmp_path, source, backend, name="", commands=()):
    path = tmp_path / "shader.cgl"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    if name:
        (tmp_path / name).write_text(code)
    for command in map(str.split, commands):
        if shutil.which(command[0]) is not None:
            result = subprocess.run(
                command, cwd=tmp_path, capture_output=True, text=True
            )
            assert result.returncode == 0, result.stderr + result.stdout + code
    return code


def test_wgsl_vector_members_take_the_type_argument(tmp_path):
    code = _translate(tmp_path, STRUCTS, "wgsl", "out.wgsl", ["naga out.wgsl"])
    assert "v: vec2<f32>," in code
    assert "p: vec3<i32>," in code and "q: array<vec2<i32>, 2>," in code
    assert "<T>" not in code


def test_spirv_vector_members_take_the_type_argument(tmp_path):
    commands = ["spirv-as out.spvasm -o out.spv", "spirv-val out.spv"]
    code = _translate(tmp_path, STRUCTS, "vulkan", "out.spvasm", commands)
    assert "OpName" in code and '"VBox_float"' in code and '"IVec_int"' in code


def test_slang_declares_an_enum_only_a_specialized_function_returns(tmp_path):
    code = _translate(tmp_path, ENUM, "slang", "out.slang", [SLANGC])
    declared = code.index("struct Result_float_int")
    assert declared < code.index("Result_float_int wrap_float(float a)")
    assert "return Result_float_int(Result_Ok, a, 0);" in code


def test_slang_refuses_a_string_payload(tmp_path):
    # A shader has no strings: the variant can be declared, but not constructed.
    code = _translate(tmp_path, STRING_PAYLOAD, "slang", "out.slang", [SLANGC])
    assert "str " not in code
    constructed = STRING_PAYLOAD.replace(
        "= ShaderError::InvalidState;", '= ShaderError::TextureError("missing");'
    )
    with pytest.raises(ValueError, match="carries a string"):
        _translate(tmp_path, constructed, "slang")
