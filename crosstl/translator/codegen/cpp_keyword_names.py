"""Program identifiers that are keywords of C++, renamed for CUDA and HIP output.

A GLSL or Rust program may name a variable ``new``, ``delete`` or ``template``. NVCC and hipcc read these as keywords
(C++20 [lex.key], with the alternative tokens of [lex.digraph]), so each such name gets underscores behind it.
"""

from __future__ import annotations

from .hlsl_keyword_names import rename_keyword_names

__all__ = ["CPP_KEYWORDS", "rename_cpp_keyword_names"]

CPP_KEYWORDS = frozenset("""
    alignas alignof and and_eq asm auto bitand bitor catch char char16_t char32_t char8_t class co_await
    co_return co_yield compl concept const_cast consteval constexpr constinit decltype delete dynamic_cast
    enum explicit export extern friend goto inline long mutable namespace new noexcept not not_eq nullptr
    operator or or_eq private protected public register reinterpret_cast requires short signed sizeof static
    static_assert static_cast template this thread_local throw try typedef typeid typename union unsigned
    using virtual volatile wchar_t xor xor_eq
    """.split())


def rename_cpp_keyword_names(ast):
    """``ast``, or a renamed copy when it declares a name that C++ reserves."""
    return rename_keyword_names(ast, CPP_KEYWORDS)
