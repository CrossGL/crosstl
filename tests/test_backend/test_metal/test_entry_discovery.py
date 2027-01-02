import os
import textwrap
from concurrent.futures import ThreadPoolExecutor

import pytest

from crosstl.backend.Metal.preprocessor import (
    ENTRY_DISCOVERY_CACHE_LIMIT,
    MetalPreprocessor,
    _discover_preprocessed_metal_entries,
    _unresolved_metal_host_name_diagnostics,
    discover_metal_entry_points,
)
from crosstl.translator.entry_discovery import (
    ENTRY_DISCOVERY_AVAILABLE,
    ENTRY_DISCOVERY_UNAVAILABLE,
)
from crosstl.translator.source_registry import SOURCE_REGISTRY, register_default_sources


@pytest.fixture(autouse=True)
def isolated_entry_discovery_cache():
    _discover_preprocessed_metal_entries.cache_clear()
    yield
    _discover_preprocessed_metal_entries.cache_clear()


def test_entry_discovery_reuses_expanded_text_without_retaining_path(monkeypatch):
    calls = []
    original = MetalPreprocessor._find_template_functions

    def counted(self, source):
        calls.append(source)
        return original(self, source)

    monkeypatch.setattr(MetalPreprocessor, "_find_template_functions", counted)
    first = discover_metal_entry_points(
        "kernel void first() {}", file_path="first.metal"
    )
    initial_calls = len(calls)
    assert initial_calls > 0
    second = discover_metal_entry_points(
        "kernel void NAME() {}", file_path="second.metal", defines={"NAME": "first"}
    )
    assert len(calls) == initial_calls
    assert second.entries == first.entries
    assert first.source_path == "first.metal"
    assert second.source_path == "second.metal"
    assert _discover_preprocessed_metal_entries.cache_info().hits == 1


def test_entry_discovery_cache_is_bounded_and_evicts_old_sources():
    for index in range(ENTRY_DISCOVERY_CACHE_LIMIT + 1):
        discover_metal_entry_points(f"kernel void entry_{index}() {{}}")
    info = _discover_preprocessed_metal_entries.cache_info()
    assert info.currsize == info.maxsize == ENTRY_DISCOVERY_CACHE_LIMIT
    assert info.misses == ENTRY_DISCOVERY_CACHE_LIMIT + 1
    discover_metal_entry_points("kernel void entry_0() {}")
    assert _discover_preprocessed_metal_entries.cache_info().misses == info.misses + 1


def test_entry_discovery_does_not_cache_failed_analysis(monkeypatch):
    original = MetalPreprocessor._find_template_functions
    calls = []

    def fail_once(self, source):
        calls.append(source)
        if len(calls) == 1:
            raise ValueError("analysis failed")
        return original(self, source)

    monkeypatch.setattr(MetalPreprocessor, "_find_template_functions", fail_once)
    source = "kernel void recovered() {}"
    with pytest.raises(ValueError, match="analysis failed"):
        discover_metal_entry_points(source)
    assert _discover_preprocessed_metal_entries.cache_info().currsize == 0
    assert [entry.name for entry in discover_metal_entry_points(source).entries] == [
        "recovered"
    ]


def test_cached_discovery_diagnostics_are_detached_across_threads():
    source = "[[host_name(UNRESOLVED)]] kernel void function() {}"
    original = discover_metal_entry_points(source)
    assert original.diagnostics[0].details == {"expression": "UNRESOLVED"}

    def discover(index):
        result = discover_metal_entry_points(source, file_path=f"entry_{index}.metal")
        result.diagnostics[0].details["expression"] = str(index)
        return result

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(discover, range(16)))
    for index, result in enumerate(results):
        assert result.source_path == f"entry_{index}.metal"
        assert result.diagnostics[0].details == {"expression": str(index)}
    assert discover_metal_entry_points(source) == original


def test_cached_discovery_reads_changed_header_with_unchanged_stat(tmp_path):
    header = tmp_path / "entry.h"
    header.write_text("kernel void first() {}", encoding="utf-8")
    source = '#include "entry.h"'
    path = str(tmp_path / "source.metal")
    first = discover_metal_entry_points(source, file_path=path)
    stat = header.stat()
    header.write_text("kernel void later() {}", encoding="utf-8")
    os.utime(header, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert header.stat().st_size == stat.st_size
    later = discover_metal_entry_points(source, file_path=path)
    assert [entry.name for entry in first.entries] == ["first"]
    assert [entry.name for entry in later.entries] == ["later"]


def test_cached_discovery_keeps_preprocessing_errors_visible(tmp_path):
    header = tmp_path / "entry.h"
    header.write_text("kernel void first() {}", encoding="utf-8")
    source = '#include "entry.h"'
    options = {"strict_preprocessor": True}
    path = str(tmp_path / "source.metal")
    first = discover_metal_entry_points(source, file_path=path, source_options=options)
    assert [entry.name for entry in first.entries] == ["first"]
    header.write_text("#error header rejected", encoding="utf-8")
    with pytest.raises(SyntaxError, match="header rejected"):
        discover_metal_entry_points(source, file_path=path, source_options=options)


def test_discovers_direct_included_and_host_named_metal_entries(tmp_path):
    include = tmp_path / "included.h"
    include.write_text(
        textwrap.dedent("""
            #if ENABLE_INCLUDED
            kernel void included_kernel(device float* output [[buffer(0)]]) {
              output[0] = 1.0f;
            }
            #endif
            """),
        encoding="utf-8",
    )
    source_path = tmp_path / "entries.metal"
    source = textwrap.dedent("""
        #include "included.h"

        // kernel void commented_kernel() {}
        #if 0
        kernel void inactive_kernel() {}
        #endif

        // This helper is used by a templated kernel.
        // An example may contain [kernel] in documentation.
        float helper(float value) {
          return value;
        }

        template <typename T>
        [[kernel]] void convert(device T* output [[buffer(0)]]) {
          output[0] = T(helper(1.0f));
        }

        template [[host_name("convert_float")]] [[kernel]]
        decltype(convert<float>) convert<float>;

        kernel void direct_kernel(device float* output [[buffer(0)]]) {
          output[0] = 2.0f;
        }

        [[host_name("renamed_kernel")]]
        kernel void source_name(device float* output [[buffer(0)]]) {
          output[0] = 3.0f;
        }
        """)
    source_path.write_text(source, encoding="utf-8")

    discovery = discover_metal_entry_points(
        source,
        file_path=str(source_path),
        include_paths=[str(tmp_path)],
        defines={"ENABLE_INCLUDED": "1"},
    )

    assert discovery.status == ENTRY_DISCOVERY_AVAILABLE
    assert [entry.name for entry in discovery.entries] == [
        "included_kernel",
        "convert_float",
        "direct_kernel",
        "renamed_kernel",
    ]
    assert [entry.stage for entry in discovery.entries] == ["compute"] * 4
    assert [entry.provenance.kind for entry in discovery.entries] == [
        "concrete",
        "host-named-materialization",
        "concrete",
        "concrete",
    ]
    assert discovery.entries[1].provenance.declared_name == "convert"
    assert discovery.entries[1].provenance.template_arguments == ("float",)
    assert discovery.entries[3].provenance.declared_name == "source_name"
    assert discovery.diagnostics == ()


def test_ignores_commented_entries_and_reports_dynamic_host_name():
    source = textwrap.dedent("""
        #define instantiate_kernel(name, func, ...) template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
        // instantiate_kernel("commented", convert, float)
        /*
        template [[host_name("also_commented")]] [[kernel]]
        decltype(convert<float>) convert<float>;
        */

        template <typename T>
        [[kernel]] void convert(device T* output [[buffer(0)]]) {
          output[0] = T(1);
        }

        template [[host_name(EXPORTED_NAME)]] [[kernel]]
        decltype(convert<float>) convert<float>;
        """)

    discovery = discover_metal_entry_points(source, file_path="entries.metal")

    assert discovery.entries == ()
    assert [diagnostic.code for diagnostic in discovery.diagnostics] == [
        "source.entry-discovery.unresolved-host-name"
    ]
    assert discovery.diagnostics[0].details == {"expression": "EXPORTED_NAME"}


def test_source_registry_reports_unavailable_entry_discovery():
    register_default_sources()
    cgl_spec = SOURCE_REGISTRY.get("cgl")
    assert cgl_spec is not None

    discovery = cgl_spec.discover_entry_points(
        "shader Empty {}",
        file_path="empty.cgl",
    )

    assert discovery.status == ENTRY_DISCOVERY_UNAVAILABLE
    assert discovery.source_backend == "cgl"
    assert discovery.source_path == "empty.cgl"
    assert discovery.entries == ()
    assert discovery.diagnostics == ()


@pytest.mark.parametrize(
    "spans",
    [
        [],
        [(0, 0)],
        [(0, 1), (2, 3)],
        [(9, 4), (4, 4)],
        [(0, 30), (5, 10)],
        [(5, 10), (0, 30)],
        [(0, 5), (5, 10), (5, 10)],
        [(10, 20), (0, 15), (30, 40)],
    ],
)
def test_discovery_exclusions_match_half_open_interval_membership(spans):
    preprocessor = MetalPreprocessor()
    for position in range(-1, 42):
        expected = any(start <= position < end for start, end in spans)
        assert (preprocessor._containing_span(position, spans) is not None) == expected


def test_unresolved_host_names_keep_locations_outside_unsorted_exclusions():
    source = "host_name(FIRST) host_name(SECOND) host_name(THIRD)"
    first = source.index("host_name")
    second = source.index("host_name", first + 1)
    third = source.index("host_name", second + 1)
    spans = [(third + 1, len(source)), (first, second), (first, first + 1)]

    diagnostics = _unresolved_metal_host_name_diagnostics(
        MetalPreprocessor(), source, spans
    )

    assert [item.details for item in diagnostics] == [
        {"expression": "SECOND"},
        {"expression": "THIRD"},
    ]
    assert [item.location.offset for item in diagnostics] == [second, third]


def test_entry_discovery_indexes_large_exclusion_lists_once(monkeypatch):
    count = 256
    source = "template <typename T> [[kernel]] void convert(device T* out) {}\n"
    source += "\n".join(
        f"// host_name(COMMENT_{index})\n"
        f'template [[host_name("convert_{index}")]] [[kernel]] '
        "decltype(convert<float>) convert<float>;"
        for index in range(count)
    )
    large_builds = []
    large_queries = {}
    original = MetalPreprocessor._build_containing_span_lookup
    original_lookup = MetalPreprocessor._containing_span

    def counted_build(spans):
        if len(spans) >= count:
            large_builds.append(spans)
        return original(spans)

    def counted_lookup(self, position, spans):
        if len(spans) >= count:
            large_queries[id(spans)] = large_queries.get(id(spans), 0) + 1
        return original_lookup(self, position, spans)

    monkeypatch.setattr(
        MetalPreprocessor, "_build_containing_span_lookup", staticmethod(counted_build)
    )
    monkeypatch.setattr(MetalPreprocessor, "_containing_span", counted_lookup)
    discovery = discover_metal_entry_points(
        source, source_options={"preprocess": False}
    )

    assert [entry.name for entry in discovery.entries] == [
        f"convert_{index}" for index in range(count)
    ]
    assert discovery.diagnostics == ()
    assert large_builds
    assert len({id(spans) for spans in large_builds}) == len(large_builds)
    assert max(large_queries.values()) >= 2 * count


def test_discovery_exclusion_queries_do_not_rescan_span_collections():
    class CountedSpans(list):
        reads = 0

        def __getitem__(self, index):
            self.reads += 1
            return super().__getitem__(index)

        def __iter__(self):
            for index in range(len(self)):
                yield self[index]

    count = 4096
    spans = CountedSpans((index * 3, index * 3 + 2) for index in range(count))
    preprocessor = MetalPreprocessor()
    assert preprocessor._containing_span(0, spans) == (0, 2)
    spans.reads = 0

    for index in range(count):
        assert preprocessor._containing_span(index * 3, spans) == (
            index * 3,
            index * 3 + 2,
        )
    assert spans.reads <= 4 * count


def test_entry_discovery_rebuilds_indexes_for_changed_includes_and_defines(tmp_path):
    include = tmp_path / "entries.h"
    include.write_text("kernel void first() {}\n", encoding="utf-8")
    source = '#if ENABLE_ENTRIES\n#include "entries.h"\n#endif\n'
    path = tmp_path / "main.metal"

    def discover(enabled):
        return discover_metal_entry_points(
            source,
            file_path=str(path),
            include_paths=[str(tmp_path)],
            defines={"ENABLE_ENTRIES": str(enabled)},
        )

    first = discover(1)
    assert [entry.name for entry in first.entries] == ["first"]
    assert discover(1) == first
    assert discover(0).entries == ()
    include.write_text(
        "// kernel void first() {}\nkernel void next() {}\n", encoding="utf-8"
    )
    next_result = discover(1)
    assert [entry.name for entry in next_result.entries] == ["next"]
    assert next_result.diagnostics == ()
    assert discover(0).entries == ()


def test_entry_discovery_keeps_source_option_indexes_isolated():
    source = textwrap.dedent("""
        #define EXPORTED_NAME "converted"
        template <typename T> [[kernel]] void convert(device T* out) {}
        template [[host_name(EXPORTED_NAME)]] [[kernel]]
        decltype(convert<float>) convert<float>;
        """)

    expanded = discover_metal_entry_points(source)
    assert [entry.name for entry in expanded.entries] == ["converted"]
    assert expanded.diagnostics == ()
    raw = discover_metal_entry_points(source, source_options={"preprocess": False})
    assert raw.entries == ()
    assert [item.details for item in raw.diagnostics] == [
        {"expression": "EXPORTED_NAME"}
    ]
    assert discover_metal_entry_points(source) == expanded


@pytest.mark.parametrize(
    "declaration",
    [
        "[[patch(quad, 4)]]\nvertex float4 patchPoint(float2 uv [[position_in_patch]])",
        "vertex [[patch(triangle, 3)]] float4 patchPoint()",
        "[[patch /* shape */ (quad)]] vertex float4 patchPoint()",
        "vertex float4 patchPoint() [[patch(triangle, 3)]]",
    ],
)
def test_patch_vertex_discovery_uses_the_evaluation_stage(declaration):
    source = declaration + """ { return float4(0); }
    /* [[patch(quad, 4)]] */
    vertex float4 regular(uint patch [[vertex_id]]) { return float4(patch); }
    vertex float4 plain(uint x [[patch_id]]) { return float4(x); }
    kernel void update() { /* patch(quad, 4) */ }
    """
    entries = discover_metal_entry_points(source).entries
    assert [(e.name, e.stage) for e in entries] == [
        ("patchPoint", "tessellation_evaluation"),
        ("regular", "vertex"),
        ("plain", "vertex"),
        ("update", "compute"),
    ]
