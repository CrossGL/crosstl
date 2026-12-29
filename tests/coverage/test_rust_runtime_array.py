"""spirv_std's RuntimeArray methods and debug_printf macros in the Rust feature list, and their probes."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, probes, rust_runtime_arrays, rustgpu, validators
from tools.coverage.features import spirv_std
from tools.coverage.model import DIRECTIONS, STRING, VOID, Result, Type
from tools.coverage.spellings import SUBSCRIPT
from tools.coverage.storage_probes import buffer_probe

# An excerpt of spirv-std 0.11's runtime_array.rs, whose asm! strings decorate the index non-uniform.
RUNTIME_ARRAY = r"""
/// Dynamically-sized arrays in Rust carry around their length as the second half of a tuple.
#[spirv(runtime_array)]
pub struct RuntimeArray<T> {
    _anti_zst_padding: core::mem::MaybeUninit<u32>,
    _phantom: PhantomData<T>,
}

impl<T> RuntimeArray<T> {
    /// Index the array. Unfortunately, because the length of the runtime array cannot be known,
    /// this function will happily index outside of the bounds of the array, and so is unsafe.
    #[spirv_std_macros::gpu_only]
    pub unsafe fn index(&self, index: usize) -> &T {
        unsafe {
            let mut result = core::mem::MaybeUninit::uninit();
            asm! {
                "OpDecorate %index NonUniform",
                "%result = OpAccessChain typeof*{result} {this} %index",
                "OpStore {result} %result",
            }
            result.assume_init()
        }
    }

    #[spirv_std_macros::gpu_only]
    pub unsafe fn index_mut(&mut self, index: usize) -> &mut T {
        unsafe {
            let mut result = core::mem::MaybeUninit::uninit();
            asm! {
                "%result = OpAccessChain typeof*{result} {this} %index",
            }
            result.assume_init()
        }
    }
}
"""

# An excerpt of spirv-std 0.11's macros/src/lib.rs: two print macros among the crate's other procedural macros.
MACROS = r"""
#[proc_macro]
#[allow(nonstandard_style)]
pub fn Image(item: TokenStream) -> TokenStream {
    let output = syn::parse_macro_input!(item as image::ImageType).into_token_stream();
    output.into()
}

/// Print a formatted string using the debug printf extension.
#[proc_macro]
pub fn debug_printf(input: TokenStream) -> TokenStream {
    debug_printf_inner(syn::parse_macro_input!(input as DebugPrintfInput))
}

/// Similar to `debug_printf` but appends a newline to the format string.
#[proc_macro]
pub fn debug_printfln(input: TokenStream) -> TokenStream {
    let mut input = syn::parse_macro_input!(input as DebugPrintfInput);
    input.format_string.push('\n');
    debug_printf_inner(input)
}
"""


@pytest.fixture(scope="module")
def arrays():
    return {f.name: f for f in spirv_std.runtime_arrays(RUNTIME_ARRAY)}


@pytest.fixture(scope="module")
def prints():
    return {f.name: f for f in spirv_std.debug_printf(MACROS)}


def test_runtime_array_methods_return_references_to_words(arrays):
    assert sorted(arrays) == ["RuntimeArray::index", "RuntimeArray::index_mut"]
    index = arrays["RuntimeArray::index"]
    assert index.signature.result.opaque == "&u32"
    assert index.signature.params[0].type.opaque == spirv_std.RUNTIME_ARRAY
    assert index.signature.params[1].type == Type("usize")
    mutable = arrays["RuntimeArray::index_mut"]
    assert mutable.signature.params[0].type.opaque == spirv_std.MUTABLE_RUNTIME_ARRAY
    for feature in arrays.values():
        assert feature.crossgl == SUBSCRIPT
        assert feature.counterpart.params[1].type == Type("uint")


def test_runtime_array_probes_index_a_storage_buffer_of_words(arrays):
    native = probes.build(arrays["RuntimeArray::index_mut"], "rust").source
    assert "use spirv_std::RuntimeArray;" in native
    assert (
        "#[spirv(storage_buffer, descriptor_set = 0, binding = 8)] u0: &mut RuntimeArray<u32>,"
        in native
    )
    assert "let r: u32 = *(unsafe { u0.index_mut(a1) });" in native
    crossgl = probes.build(arrays["RuntimeArray::index"], "crossgl").source
    assert "buffer uint* u0;" in crossgl
    assert "uint r = u0[a1];" in crossgl


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_only_runtime_array_word_loads_share_an_index_buffer(arrays, direction):
    for feature in arrays.values():
        source = probes.build(feature, "rust").reads
        target = probes.build(feature, "crossgl").reads
        assert source != target
        assert rust_runtime_arrays.same_storage(feature, source, target)
        for wrong in (
            ("int", target[1]),
            ("uint64", target[1]),
            target * 2,
            target[:-1],
        ):
            assert not rust_runtime_arrays.same_storage(feature, source, wrong)
        row = Result(feature, direction, "supported")
        probe = buffer_probe(row)
        assert probe.slots(False) == (0, 8, 1)
        assert probe.slots(True) == (0, 2 if direction == "output" else 8, 1)
        assert not probe.writable_inputs
        indices, words = probe.inputs()
        assert indices.dtype == words.dtype == np.uint32
        assert len(indices) == len(words) == probe.threads == probe.out_count
        assert sorted(indices) == list(range(len(words)))
        assert np.all(indices != np.arange(len(words)))
        assert len(np.unique(words)) == len(words)
        assert probe.check_native(words[indices]) == (True, {})
        for invalid in (words, words[indices ^ 1], words[indices][:-1]):
            assert not probe.check_native(invalid)[0]
        assert not buffer_probe(row, via_spirv=False)
        assert not buffer_probe(replace(row, reference="rust"))
        assert not buffer_probe(replace(row, direction="pair", into="hlsl"))
        for change in (
            {"signature": None},
            {"counterpart": None},
            {"group": ""},
            {"stage": "fragment"},
            {"target": "other"},
        ):
            assert not buffer_probe(replace(row, feature=replace(feature, **change)))


def _module(receiver):
    # The index block has its own type so a defect on just this binding cannot hide behind the other two.
    return f"""OpEntryPoint GLCompute %main "probe"
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %indices Binding 0
OpDecorate %indices DescriptorSet 0
OpDecorate %words Binding {receiver}
OpDecorate %words DescriptorSet 0
OpDecorate %result Binding 1
OpDecorate %result DescriptorSet 0
OpDecorate %indexArray ArrayStride 4
OpDecorate %otherArray ArrayStride 4
OpDecorate %indexBlock Block
OpDecorate %otherBlock Block
OpMemberDecorate %indexBlock 0 Offset 0
OpMemberDecorate %otherBlock 0 Offset 0
%index = OpTypeInt 32 0
%uint = OpTypeInt 32 0
%indexArray = OpTypeRuntimeArray %index
%otherArray = OpTypeRuntimeArray %uint
%indexBlock = OpTypeStruct %indexArray
%otherBlock = OpTypeStruct %otherArray
%ip = OpTypePointer StorageBuffer %indexBlock
%op = OpTypePointer StorageBuffer %otherBlock
%indices = OpVariable %ip StorageBuffer
%result = OpVariable %op StorageBuffer
%words = OpVariable %op StorageBuffer
"""


@pytest.mark.parametrize(
    "before,after",
    [
        ("%index = OpTypeInt 32 0", "%index = OpTypeInt 64 0"),
        ("%index = OpTypeInt 32 0", "%index = OpTypeInt 32 1"),
        ("%indexArray ArrayStride 4", "%indexArray ArrayStride 8"),
        ("%indexBlock 0 Offset 0", "%indexBlock 0 Offset 4"),
        ("%indices Binding 0", "%indices Binding 3"),
        ("%indices DescriptorSet 0", "%indices DescriptorSet 1"),
        ("OpDecorate %indices DescriptorSet 0", ""),
        ("%otherArray ArrayStride 4", "%otherArray ArrayStride 8"),
    ],
)
def test_runtime_array_layout_is_proved_before_dispatch(
    arrays, tmp_path, monkeypatch, before, after
):
    from tests.conformance import runner

    def run(cases, *args, **kwargs):
        assert [case.id for case in cases] == ["00001-native"]
        return [dict(case=cases[0].id, outcome="preserved", runtime="vulkan-lavapipe")]

    monkeypatch.setattr(runner, "run_suite", run)
    monkeypatch.setattr(execution, "as_spirv", lambda lang, text, **kwargs: text)
    native, output = _module(8), _module(2)
    rows = [
        Result(arrays["RuntimeArray::index"], "output", "supported", sources=sources)
        for sources in (
            (native.replace(before, after), output),
            (native, output.replace(before, after)),
        )
    ]
    runs, skipped = execution._execute(
        "rust", list(enumerate(rows)), {}, tmp_path, True
    )
    assert skipped[0].startswith("its native probe did not run (harness-error)")
    assert set(runs) == {1}
    *args, floating = runs[1]
    bad = execution._judge(rows[1], *args, 1, floating=floating)
    assert bad.outcome == "wrong" and execution.REBOUND in bad.detail
    args[0] = None
    missing = execution._judge(rows[1], *args, 1, floating=floating)
    assert not missing.runtime and missing.outcome == "supported"


def test_print_macros_take_a_format_string_and_print_as_crossgl_does(prints):
    assert sorted(prints) == ["debug_printf!", "debug_printfln!"]
    for feature in prints.values():
        assert feature.signature.result == VOID
        assert feature.signature.params[0].type == STRING
    assert prints["debug_printf!"].crossgl == "printf"
    # debug_printfln! appends a newline to the format string.
    assert prints["debug_printfln!"].crossgl == 'printf("\\n")'


def test_print_probes_pass_a_literal_and_enable_inline_assembly(prints):
    native = probes.build(prints["debug_printfln!"], "rust").source
    assert native.startswith("#![no_std]\n#![feature(asm_experimental_arch)]\n")
    assert 'unsafe { spirv_std::debug_printfln!("") };' in native
    crossgl = probes.build(prints["debug_printfln!"], "crossgl").source
    assert 'printf("\\n");' in crossgl
    assert 'printf("");' in probes.build(prints["debug_printf!"], "crossgl").source


def test_rust_gpu_enables_non_semantic_instructions():
    assert "SPV_KHR_non_semantic_info" in rustgpu.EXTENSIONS


@pytest.mark.skipif(
    not validators.available("rust"), reason="rust-gpu is not installed"
)
def test_runtime_array_and_print_probes_compile_with_rust_gpu(arrays, prints):
    for feature in [*arrays.values(), *prints.values()]:
        probe = probes.build(feature, "rust")
        verdict = validators.validate("rust", probe.source, entry=probe.entry)
        assert verdict.accepted, (feature.name, verdict.log)
