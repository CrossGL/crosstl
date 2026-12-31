"""Registry for source-language parsers and reverse code generators."""

from __future__ import annotations

import inspect
import os
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from .entry_discovery import SourceEntryDiscovery
from .keyword_type_names import rename_keyword_types
from .lexer import Lexer as CglLexer
from .parser import Parser as CglParser
from .refusals import RegistryRefusal, TranslatorArgumentError
from .thread_builtin_names import rename_thread_builtin_variables


def _normalize_source_name(name: str) -> str:
    if not isinstance(name, str):
        raise TranslatorArgumentError(f"Source name must be a string, got {type(name)}")
    return name.strip().lower()


def _normalize_extension(ext: str) -> str:
    ext = ext.strip().lower()
    if not ext:
        return ext
    return ext if ext.startswith(".") else f".{ext}"


def _coerce_path_or_extension(path_or_ext: str | os.PathLike[str]) -> str:
    path_or_ext = os.fspath(path_or_ext)
    if not isinstance(path_or_ext, str):
        raise TranslatorArgumentError(
            "Source path or extension must be a string or path-like object "
            f"returning str, got {type(path_or_ext)}"
        )
    return path_or_ext


def _extract_tokens(lexer) -> Any:
    if hasattr(lexer, "tokens") and lexer.tokens:
        return lexer.tokens
    if hasattr(lexer, "tokenize"):
        result = lexer.tokenize()
        if result is not None:
            return result
        if hasattr(lexer, "tokens") and lexer.tokens:
            return lexer.tokens
    if hasattr(lexer, "get_tokens"):
        result = lexer.get_tokens()
        if result is not None:
            return result
    if hasattr(lexer, "token_generator"):
        return list(lexer.token_generator())
    raise RegistryRefusal(f"Unsupported lexer interface: {type(lexer)}")


def _accepts_keyword(callable_obj, keyword: str) -> bool:
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return False
    parameter = signature.parameters.get(keyword)
    return (
        parameter is not None
        and parameter.kind in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        }
    ) or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


@dataclass(frozen=True)
class SourceSpec:
    """Descriptor for a source language frontend.

    A source spec connects file extensions and aliases to a lazily imported
    lexer/parser pair. Specs can also provide a reverse code generator factory
    when the source language can be converted back into CrossGL.
    """

    name: str
    extensions: Sequence[str]
    load_lexer_parser: Callable[[], tuple[type, type]]
    reverse_codegen_factory: Callable[..., Any] | None = None
    aliases: Sequence[str] = ()
    shader_type_from_path: Callable[[str], str | None] | None = None
    native_directive_classifier: (
        Callable[[str, str], Mapping[str, Any] | None] | None
    ) = None
    entry_point_discoverer: Callable[..., SourceEntryDiscovery] | None = None

    def parse(
        self,
        code: str,
        file_path: str | None = None,
        *,
        include_paths: Sequence[str] | None = None,
        defines: Mapping[str, str] | None = None,
        source_options: Mapping[str, Any] | None = None,
    ):
        """Parse source code into that source backend's AST."""
        lexer_cls, parser_cls = self.load_lexer_parser()
        lexer_kwargs = {}
        if source_options:
            for name, value in source_options.items():
                if _accepts_keyword(lexer_cls, name):
                    lexer_kwargs[name] = value
        if file_path is not None and _accepts_keyword(lexer_cls, "file_path"):
            lexer_kwargs["file_path"] = file_path
        if include_paths and _accepts_keyword(lexer_cls, "include_paths"):
            lexer_kwargs["include_paths"] = list(include_paths)
        # CrossGL's lexer leaves conditionals as they are unless it is told which macros the host defines.
        if (defines or self.name == "cgl") and _accepts_keyword(lexer_cls, "defines"):
            lexer_kwargs["defines"] = dict(defines or {})
        lexer = lexer_cls(code, **lexer_kwargs)
        tokens = _extract_tokens(lexer)
        source_names = {} if hasattr(parser_cls, "source_type_names") else None
        if self.name not in {"cgl", "wgsl"}:
            tokens = rename_keyword_types(tokens, source_names=source_names)
            tokens = rename_thread_builtin_variables(tokens, self.name)
        parser_kwargs = {}
        if _accepts_keyword(parser_cls, "source"):
            # The lexer's text is the preprocessed text the token lines refer to.
            parser_kwargs["source"] = getattr(lexer, "code", code)
        if (
            file_path is not None
            and self.shader_type_from_path is not None
            and _accepts_keyword(parser_cls, "shader_type")
        ):
            shader_type = self.shader_type_from_path(file_path)
            if shader_type:
                parser_kwargs["shader_type"] = shader_type
        if file_path is not None and _accepts_keyword(parser_cls, "file_path"):
            parser_kwargs["file_path"] = file_path
        if source_options:
            for name, value in source_options.items():
                if _accepts_keyword(parser_cls, name):
                    parser_kwargs[name] = value
        parser = parser_cls(tokens, **parser_kwargs)
        if source_names:
            parser.source_type_names.update(source_names)
        return parser.parse()

    def frontend_source_options(
        self, source_options: Mapping[str, Any] | None
    ) -> dict[str, Any]:
        """The options that this language's lexer, parser or importer takes."""
        takers = [*self.load_lexer_parser(), self.reverse_codegen_factory]
        return {
            name: value
            for name, value in (source_options or {}).items()
            if any(taker and _accepts_keyword(taker, name) for taker in takers)
        }

    def supports_lexer_keyword(self, keyword: str) -> bool:
        """Return whether this source frontend accepts a lexer keyword option."""
        lexer_cls, _parser_cls = self.load_lexer_parser()
        return _accepts_keyword(lexer_cls, keyword)

    def create_reverse_codegen(
        self, source_options: Mapping[str, Any] | None = None
    ) -> Any | None:
        """Construct a reverse code generator with its supported source options."""
        factory = self.reverse_codegen_factory
        if factory is None:
            return None
        factory_kwargs = {}
        if source_options:
            factory_kwargs = {
                name: value
                for name, value in source_options.items()
                if _accepts_keyword(factory, name)
            }
        return factory(**factory_kwargs)

    def classify_native_directive(
        self, directive: str, payload: str
    ) -> Mapping[str, Any] | None:
        if self.native_directive_classifier is None:
            return None
        return self.native_directive_classifier(
            _normalize_source_name(directive),
            payload.strip(),
        )

    def discover_entry_points(
        self,
        code: str,
        file_path: str | None = None,
        *,
        include_paths: Sequence[str] | None = None,
        defines: Mapping[str, str] | None = None,
        source_options: Mapping[str, Any] | None = None,
    ) -> SourceEntryDiscovery:
        """Discover host-visible entries without running target code generation."""
        source_path = file_path or "<memory>"
        if self.entry_point_discoverer is None:
            return SourceEntryDiscovery.unavailable(
                source_backend=_normalize_source_name(self.name),
                source_path=source_path,
            )

        kwargs = {}
        for name, value in (
            ("file_path", file_path),
            ("include_paths", include_paths),
            ("defines", defines),
            ("source_options", source_options),
        ):
            if value is not None and _accepts_keyword(
                self.entry_point_discoverer, name
            ):
                kwargs[name] = value
        result = self.entry_point_discoverer(code, **kwargs)
        if not isinstance(result, SourceEntryDiscovery):
            raise TranslatorArgumentError(
                f"Source entry discoverer for '{self.name}' must return "
                "SourceEntryDiscovery"
            )
        expected_backend = _normalize_source_name(self.name)
        if result.source_backend != expected_backend:
            raise RegistryRefusal(
                f"Source entry discoverer for '{self.name}' returned backend "
                f"'{result.source_backend}'"
            )
        return result


class SourceRegistry:
    """Lookup table for source parsers by name, alias, and extension."""

    def __init__(self) -> None:
        self._by_name: dict[str, SourceSpec] = {}
        self._by_alias: dict[str, str] = {}
        self._by_extension: dict[str, str] = {}
        self._unsupported_extensions: dict[str, str] = {}

    def register(self, spec: SourceSpec, *, overwrite: bool = False) -> SourceSpec:
        """Register a source spec and all of its aliases/extensions."""
        name = _normalize_source_name(spec.name)
        if name in self._by_name and not overwrite:
            existing = self._by_name[name]
            if existing.load_lexer_parser is spec.load_lexer_parser:
                return existing
            raise RegistryRefusal(f"Source '{name}' already registered")

        self._by_name[name] = spec

        for alias in spec.aliases:
            alias_key = _normalize_source_name(alias)
            if alias_key in self._by_alias and not overwrite:
                if self._by_alias[alias_key] == name:
                    continue
                raise RegistryRefusal(f"Source alias '{alias_key}' already registered")
            self._by_alias[alias_key] = name

        for ext in spec.extensions:
            ext_key = _normalize_extension(ext)
            if not ext_key:
                continue
            if ext_key in self._by_extension and not overwrite:
                if self._by_extension[ext_key] == name:
                    continue
                raise RegistryRefusal(f"Extension '{ext_key}' already registered")
            self._by_extension[ext_key] = name
            self._unsupported_extensions.pop(ext_key, None)

        return spec

    def register_unsupported_extension(
        self, ext: str, message: str, *, overwrite: bool = False
    ) -> None:
        """Register a known-but-unsupported source extension diagnostic."""
        ext_key = _normalize_extension(ext)
        if not ext_key:
            raise RegistryRefusal("Unsupported source extension must be non-empty")
        if ext_key in self._by_extension and not overwrite:
            raise RegistryRefusal(f"Extension '{ext_key}' already registered")
        if ext_key in self._unsupported_extensions and not overwrite:
            if self._unsupported_extensions[ext_key] == message:
                return
            raise RegistryRefusal(
                f"Unsupported extension '{ext_key}' already registered"
            )
        self._unsupported_extensions[ext_key] = message

    def unsupported_extension_message(
        self, path_or_ext: str | os.PathLike[str]
    ) -> str | None:
        """Return the diagnostic for a known-but-unsupported source extension."""
        path_or_ext = _coerce_path_or_extension(path_or_ext)
        compound_unsupported_message = _compound_unsupported_extension_message(
            path_or_ext
        )
        if compound_unsupported_message:
            return compound_unsupported_message

        ext = path_or_ext
        if path_or_ext:
            looks_like_path = os.path.basename(path_or_ext) != path_or_ext
            looks_like_filename = not path_or_ext.startswith(".") and "." in path_or_ext
            if looks_like_path or looks_like_filename:
                _, ext = os.path.splitext(path_or_ext)
        ext_key = _normalize_extension(ext or "")
        unsupported_message = self._unsupported_extensions.get(ext_key)
        if unsupported_message:
            return unsupported_message
        if ext_key.startswith("."):
            _, trailing_ext = os.path.splitext(ext_key)
            if trailing_ext and trailing_ext != ext_key:
                return self._unsupported_extensions.get(trailing_ext)
        return None

    def resolve_name(self, name: str) -> str | None:
        """Resolve a source name or alias to its canonical registry name."""
        if not name:
            return None
        key = _normalize_source_name(name)
        if key in self._by_name:
            return key
        return self._by_alias.get(key)

    def get(self, name: str) -> SourceSpec | None:
        """Return the source spec registered for a name or alias."""
        resolved = self.resolve_name(name)
        if not resolved:
            return None
        return self._by_name.get(resolved)

    def get_by_extension(
        self, path_or_ext: str | os.PathLike[str]
    ) -> SourceSpec | None:
        """Return the source spec registered for a file path or extension."""
        path_or_ext = _coerce_path_or_extension(path_or_ext)
        unsupported_message = self.unsupported_extension_message(path_or_ext)
        if unsupported_message:
            raise RegistryRefusal(unsupported_message)

        ext = path_or_ext
        if path_or_ext:
            looks_like_path = os.path.basename(path_or_ext) != path_or_ext
            looks_like_filename = not path_or_ext.startswith(".") and "." in path_or_ext
            if looks_like_path or looks_like_filename:
                _, ext = os.path.splitext(path_or_ext)
        ext_key = _normalize_extension(ext or "")
        name = self._by_extension.get(ext_key)
        if not name and ext_key.startswith("."):
            _, trailing_ext = os.path.splitext(ext_key)
            if trailing_ext and trailing_ext != ext_key:
                name = self._by_extension.get(_normalize_extension(trailing_ext))
        if not name:
            return None
        return self._by_name.get(name)

    def names(self) -> Sequence[str]:
        """Return registered canonical source names in sorted order."""
        return sorted(self._by_name.keys())

    def extensions(self) -> Sequence[str]:
        """Return registered source file extensions in sorted order."""
        return sorted(self._by_extension.keys())


SOURCE_REGISTRY = SourceRegistry()

BINARY_SPIRV_UNSUPPORTED_MESSAGE = (
    "Binary SPIR-V input files (.spv, .spirv) of a project are taken for compiled "
    "output, not for sources; translate one by itself with crosstl.translate, or "
    "provide SPIR-V assembly (.spvasm)."
)
SPIRV_JSON_UNSUPPORTED_MESSAGE = (
    "SPIR-V JSON files (.spv.json, .spirv.json) are not supported; provide the "
    "binary module (.spv) or SPIR-V assembly (.spvasm)."
)
METAL_BINARY_UNSUPPORTED_MESSAGE = (
    "Compiled Metal artifacts (.air, .metallib) are not supported; provide "
    "Metal source (.metal) first."
)
DIRECTX_BINARY_UNSUPPORTED_MESSAGE = (
    "Compiled DirectX shader binaries (.cso, .dxbc, .dxil) are not supported; "
    "provide HLSL source (.hlsl, .hlsli, .fx, .fxh) first."
)
CUDA_ARTIFACT_UNSUPPORTED_MESSAGE = (
    "Generated CUDA/NVIDIA artifacts (.ptx, .cubin, .fatbin) are not supported; "
    "provide CUDA source (.cu, .cuh, .cuda) first."
)
HIP_ARTIFACT_UNSUPPORTED_MESSAGE = (
    "Compiled HIP/ROCm artifacts (.hsaco) are not supported; provide HIP source "
    "(.hip) first."
)
WGSL_SOURCE_UNSUPPORTED_MESSAGE = (
    "WESL source files (.wesl) and WGSL JSON artifacts (.wgsl.json) are not "
    "supported; provide the WGSL module (.wgsl) itself."
)
WEBGL_SOURCE_UNSUPPORTED_MESSAGE = (
    "WebGL target files (.webgl.glsl) are not read as source by their extension; "
    "pass source_backend='webgl' (--source-backend webgl) to read GLSL ES 3.00 "
    "source, or use a GLSL extension such as .vert or .frag."
)

_COMPOUND_UNSUPPORTED_EXTENSION_MESSAGES = {
    ".spv.json": SPIRV_JSON_UNSUPPORTED_MESSAGE,
    ".spirv.json": SPIRV_JSON_UNSUPPORTED_MESSAGE,
    ".air.json": METAL_BINARY_UNSUPPORTED_MESSAGE,
    ".metallib.json": METAL_BINARY_UNSUPPORTED_MESSAGE,
    ".cso.json": DIRECTX_BINARY_UNSUPPORTED_MESSAGE,
    ".dxbc.json": DIRECTX_BINARY_UNSUPPORTED_MESSAGE,
    ".dxil.json": DIRECTX_BINARY_UNSUPPORTED_MESSAGE,
    ".ptx.json": CUDA_ARTIFACT_UNSUPPORTED_MESSAGE,
    ".cubin.json": CUDA_ARTIFACT_UNSUPPORTED_MESSAGE,
    ".fatbin.json": CUDA_ARTIFACT_UNSUPPORTED_MESSAGE,
    ".hsaco.json": HIP_ARTIFACT_UNSUPPORTED_MESSAGE,
    ".wgsl.json": WGSL_SOURCE_UNSUPPORTED_MESSAGE,
    ".wesl.json": WGSL_SOURCE_UNSUPPORTED_MESSAGE,
    ".webgl.glsl": WEBGL_SOURCE_UNSUPPORTED_MESSAGE,
    ".webgl.glsl.json": WEBGL_SOURCE_UNSUPPORTED_MESSAGE,
}


def _compound_unsupported_extension_message(path_or_ext: str) -> str | None:
    if not path_or_ext:
        return None
    normalized = path_or_ext.strip().lower()
    basename = os.path.basename(normalized)
    for suffix, message in _COMPOUND_UNSUPPORTED_EXTENSION_MESSAGES.items():
        if normalized == suffix or basename.endswith(suffix):
            return message
    return None


def _load_cgl():
    return CglLexer, CglParser


def _load_directx():
    from crosstl.backend.DirectX import HLSLLexer, HLSLParser

    return HLSLLexer, HLSLParser


def _load_metal():
    from crosstl.backend.Metal import MetalLexer, MetalParser

    return MetalLexer, MetalParser


def _discover_metal_entry_points(
    code: str,
    file_path: str | None = None,
    *,
    include_paths: Sequence[str] | None = None,
    defines: Mapping[str, str] | None = None,
    source_options: Mapping[str, Any] | None = None,
) -> SourceEntryDiscovery:
    from crosstl.backend.Metal.preprocessor import discover_metal_entry_points

    return discover_metal_entry_points(
        code,
        file_path=file_path,
        include_paths=include_paths,
        defines=defines,
        source_options=source_options,
    )


def _classify_metal_native_directive(
    directive: str, payload: str
) -> Mapping[str, Any] | None:
    normalized_payload = " ".join(payload.split())
    if directive == "mode":
        return {
            "kind": "mode",
            "payload": normalized_payload,
            "handlingStatus": "preserved",
        }
    if directive != "name":
        return None
    if normalized_payload.endswith("\\"):
        normalized_payload = normalized_payload[:-1].rstrip()
    if normalized_payload.endswith(","):
        normalized_payload = normalized_payload[:-1].rstrip()
    return {
        "kind": "name",
        "payload": normalized_payload,
        "handlingStatus": "preserved",
    }


def _load_glsl():
    from crosstl.backend.GLSL import GLSLLexer, GLSLParser

    return GLSLLexer, GLSLParser


def _load_slang():
    from crosstl.backend.slang import SlangLexer, SlangParser

    return SlangLexer, SlangParser


def _load_spirv():
    from crosstl.backend.SPIRV import VulkanLexer, VulkanParser

    return VulkanLexer, VulkanParser


def _load_wgsl():
    from crosstl.backend.WGSL import WgslLexer, WgslParser

    return WgslLexer, WgslParser


def _load_mojo():
    from crosstl.backend.Mojo import MojoLexer, MojoParser

    return MojoLexer, MojoParser


def _load_rust():
    from crosstl.backend.Rust import RustLexer, RustParser

    return RustLexer, RustParser


def _load_cuda():
    from crosstl.backend.CUDA import CudaLexer, CudaParser

    return CudaLexer, CudaParser


def _load_hip():
    from crosstl.backend.HIP import HipLexer, HipParser

    return HipLexer, HipParser


def _load_opencl():
    from crosstl.backend.OpenCL import OpenCLLexer, OpenCLParser

    return OpenCLLexer, OpenCLParser


def _reverse_directx(
    matrix_packing=None,
    trigonometric_reduction=None,
    floating_point_contraction=None,
    unorm_store_rounding=None,
    zero_base_vertex=False,
    domain_partitioning=None,
    domain_output_topology=None,
    binary32_multiplication_profile=None,
    storage_image_formats=None,
):
    from crosstl.backend.DirectX.DirectxCrossGLCodeGen import HLSLToCrossGLConverter

    return HLSLToCrossGLConverter(
        matrix_packing=matrix_packing,
        trigonometric_reduction=trigonometric_reduction,
        floating_point_contraction=floating_point_contraction,
        unorm_store_rounding=unorm_store_rounding,
        zero_base_vertex=zero_base_vertex,
        domain_partitioning=domain_partitioning,
        domain_output_topology=domain_output_topology,
        binary32_multiplication_profile=binary32_multiplication_profile,
        storage_image_formats=storage_image_formats,
    )


def _reverse_metal(
    cooperative_matrix_fragment_mapping=None,
    cooperative_matrix_fragment_mapping_provenance=None,
    preserve_pointer_pointee_const=True,
    resolve_standard_remove_cv_aliases=True,
    preserve_resource_origins=False,
    keep_target_constant_layouts=False,
    binary32_fma_profile=None,
    binary32_division_profile=None,
    binary16_remainder_profile=None,
    binary16_widening_profile=None,
    binary32_comparison_profile=None,
    binary32_boolean_conversion_profile=None,
    binary32_remainder_profile=None,
    binary32_additive_profile=None,
    binary32_multiplication_profile=None,
    binary32_atan2_profile=None,
    binary32_log_profile=None,
    binary32_log2_operand_profile=None,
    binary32_log2_accuracy_profile=None,
    binary32_sqrt_profile=None,
    binary32_rsqrt_profile=None,
    binary32_power_operand_profile=None,
    binary32_power_accuracy_profile=None,
    floating_contraction_profile=None,
    binary32_trigonometric_accuracy_profile=None,
    threadgroup_size=None,
    domain_partitioning=None,
    domain_output_topology=None,
    storage_image_formats=None,
):
    from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalToCrossGLConverter

    return MetalToCrossGLConverter(
        cooperative_matrix_fragment_mapping=(cooperative_matrix_fragment_mapping),
        cooperative_matrix_fragment_mapping_provenance=(
            cooperative_matrix_fragment_mapping_provenance
        ),
        preserve_pointer_pointee_const=preserve_pointer_pointee_const,
        resolve_standard_remove_cv_aliases=resolve_standard_remove_cv_aliases,
        preserve_resource_origins=preserve_resource_origins,
        keep_target_constant_layouts=keep_target_constant_layouts,
        binary32_fma_profile=binary32_fma_profile,
        binary32_division_profile=binary32_division_profile,
        binary16_remainder_profile=binary16_remainder_profile,
        binary16_widening_profile=binary16_widening_profile,
        binary32_comparison_profile=binary32_comparison_profile,
        binary32_boolean_conversion_profile=binary32_boolean_conversion_profile,
        binary32_remainder_profile=binary32_remainder_profile,
        binary32_additive_profile=binary32_additive_profile,
        binary32_multiplication_profile=binary32_multiplication_profile,
        binary32_atan2_profile=binary32_atan2_profile,
        binary32_log_profile=binary32_log_profile,
        binary32_log2_operand_profile=binary32_log2_operand_profile,
        binary32_log2_accuracy_profile=binary32_log2_accuracy_profile,
        binary32_sqrt_profile=binary32_sqrt_profile,
        binary32_rsqrt_profile=binary32_rsqrt_profile,
        binary32_power_operand_profile=binary32_power_operand_profile,
        binary32_power_accuracy_profile=binary32_power_accuracy_profile,
        floating_contraction_profile=floating_contraction_profile,
        binary32_trigonometric_accuracy_profile=binary32_trigonometric_accuracy_profile,
        threadgroup_size=threadgroup_size,
        domain_partitioning=domain_partitioning,
        domain_output_topology=domain_output_topology,
        storage_image_formats=storage_image_formats,
    )


def _reverse_glsl(*, tensor_buffers=True):
    from crosstl.backend.GLSL.openglCrossglCodegen import GLSLToCrossGLConverter

    return GLSLToCrossGLConverter(shader_type=None, tensor_buffers=tensor_buffers)


_GLSL_EXTENSION_SHADER_TYPES = {
    ".glsl": "auto",
    ".vs": "vertex",
    ".vsh": "vertex",
    ".vert": "vertex",
    ".vertex": "vertex",
    ".fs": "fragment",
    ".fsh": "fragment",
    ".frag": "fragment",
    ".fragment": "fragment",
    ".comp": "compute",
    ".cs": "compute",
    ".csh": "compute",
    ".compute": "compute",
    ".geom": "geometry",
    ".gs": "geometry",
    ".gsh": "geometry",
    ".geometry": "geometry",
    ".tesc": "tessellation_control",
    ".tcs": "tessellation_control",
    ".tese": "tessellation_evaluation",
    ".tes": "tessellation_evaluation",
    ".mesh": "mesh",
    ".task": "task",
    ".rgen": "ray_generation",
    ".rint": "ray_intersection",
    ".rahit": "ray_any_hit",
    ".rchit": "ray_closest_hit",
    ".rmiss": "ray_miss",
    ".rcall": "ray_callable",
}

_GLSL_FILENAME_STAGE_SUFFIX_TYPES = {
    "_vs": "vertex",
    "_vert": "vertex",
    "_vertex": "vertex",
    "_fs": "fragment",
    "_frag": "fragment",
    "_fragment": "fragment",
    "_comp": "compute",
    "_cs": "compute",
    "_compute": "compute",
    "_geom": "geometry",
    "_gs": "geometry",
    "_geometry": "geometry",
    "_tesc": "tessellation_control",
    "_tcs": "tessellation_control",
    "_tese": "tessellation_evaluation",
    "_tes": "tessellation_evaluation",
    "_mesh": "mesh",
    "_task": "task",
    "_rgen": "ray_generation",
    "_rint": "ray_intersection",
    "_rahit": "ray_any_hit",
    "_rchit": "ray_closest_hit",
    "_rmiss": "ray_miss",
    "_rcall": "ray_callable",
}


def _glsl_shader_type_from_path(file_path: str) -> str | None:
    stem, ext = os.path.splitext(os.path.basename(file_path))
    ext = _normalize_extension(ext)
    if not ext:
        shader_type = _GLSL_EXTENSION_SHADER_TYPES.get(_normalize_extension(stem))
        if shader_type and shader_type != "auto":
            return shader_type
    if ext == ".glsl":
        _, stage_ext = os.path.splitext(stem)
        shader_type = _GLSL_EXTENSION_SHADER_TYPES.get(_normalize_extension(stage_ext))
        if shader_type and shader_type != "auto":
            return shader_type
        shader_type = _GLSL_EXTENSION_SHADER_TYPES.get(
            _normalize_extension(stem.lstrip("."))
        )
        if shader_type and shader_type != "auto":
            return shader_type
        normalized_stem = stem.lower()
        for suffix, shader_type in _GLSL_FILENAME_STAGE_SUFFIX_TYPES.items():
            if normalized_stem.endswith(suffix):
                return shader_type
    return _GLSL_EXTENSION_SHADER_TYPES.get(ext)


def _reverse_slang(zero_base_vertex=False):
    from crosstl.backend.slang.SlangCrossGLCodeGen import SlangToCrossGLConverter

    return SlangToCrossGLConverter(zero_base_vertex=zero_base_vertex)


def _reverse_spirv():
    from crosstl.backend.SPIRV.VulkanCrossGLCodeGen import VulkanToCrossGLConverter

    return VulkanToCrossGLConverter()


def _reverse_wgsl():
    from crosstl.backend.WGSL.WgslCrossGLCodeGen import WgslToCrossGLConverter

    return WgslToCrossGLConverter()


def _reverse_mojo():
    from crosstl.backend.Mojo.MojoCrossGLCodeGen import MojoToCrossGLConverter

    return MojoToCrossGLConverter()


def _reverse_rust():
    from crosstl.backend.Rust.RustCrossGLCodeGen import RustToCrossGLConverter

    return RustToCrossGLConverter()


def _reverse_cuda(threadgroup_size=None, binary32_multiplication_profile=None):
    from crosstl.backend.CUDA.CudaCrossGLCodeGen import CudaToCrossGLConverter

    return CudaToCrossGLConverter(
        threadgroup_size=threadgroup_size,
        binary32_multiplication_profile=binary32_multiplication_profile,
    )


def _reverse_hip(threadgroup_size=None, binary32_multiplication_profile=None):
    from crosstl.backend.HIP.HipCrossGLCodeGen import HipToCrossGLConverter

    return HipToCrossGLConverter(
        threadgroup_size=threadgroup_size,
        binary32_multiplication_profile=binary32_multiplication_profile,
    )


def _reverse_opencl(threadgroup_size=None, storage_image_formats=None):
    from crosstl.backend.OpenCL.OpenCLCrossGLCodeGen import OpenCLToCrossGLConverter

    return OpenCLToCrossGLConverter(
        threadgroup_size=threadgroup_size,
        storage_image_formats=storage_image_formats,
    )


def register_default_sources() -> None:
    """Register the built-in CrossGL and native source frontends."""

    def _register(spec: SourceSpec) -> None:
        try:
            SOURCE_REGISTRY.register(spec)
        except ValueError:
            return

    def _register_unsupported_extension(ext: str, message: str) -> None:
        try:
            SOURCE_REGISTRY.register_unsupported_extension(ext, message)
        except ValueError:
            return

    _register(
        SourceSpec(
            name="cgl",
            extensions=(".cgl",),
            load_lexer_parser=_load_cgl,
            aliases=("crossgl",),
        )
    )
    _register(
        SourceSpec(
            name="directx",
            extensions=(".hlsl", ".hlsli", ".fx", ".fxh"),
            load_lexer_parser=_load_directx,
            reverse_codegen_factory=_reverse_directx,
            aliases=("hlsl", "dx"),
        )
    )
    _register(
        SourceSpec(
            name="metal",
            extensions=(".metal", ".msl"),
            load_lexer_parser=_load_metal,
            reverse_codegen_factory=_reverse_metal,
            aliases=("metal", "msl"),
            native_directive_classifier=_classify_metal_native_directive,
            entry_point_discoverer=_discover_metal_entry_points,
        )
    )
    _register(
        SourceSpec(
            name="opengl",
            extensions=(
                ".glsl",
                ".vs",
                ".vsh",
                ".fs",
                ".fsh",
                ".vert",
                ".vertex",
                ".frag",
                ".fragment",
                ".comp",
                ".cs",
                ".csh",
                ".compute",
                ".geom",
                ".gs",
                ".gsh",
                ".geometry",
                ".tesc",
                ".tcs",
                ".tese",
                ".tes",
                ".mesh",
                ".task",
                ".rgen",
                ".rint",
                ".rahit",
                ".rchit",
                ".rmiss",
                ".rcall",
            ),
            load_lexer_parser=_load_glsl,
            reverse_codegen_factory=_reverse_glsl,
            # GLSL ES 3.00, the shading language of WebGL 2, is a GLSL profile the GLSL frontend reads; its
            # ``#version 300 es`` line defines GL_ES and is kept for the GLSL and WebGL generators.
            aliases=("glsl", "ogl", "webgl", "webgl2", "essl", "glsl-es"),
            shader_type_from_path=_glsl_shader_type_from_path,
        )
    )
    _register(
        SourceSpec(
            name="slang",
            extensions=(".slang", ".slangh"),
            load_lexer_parser=_load_slang,
            reverse_codegen_factory=_reverse_slang,
            aliases=("slang",),
        )
    )
    _register(
        SourceSpec(
            name="vulkan",
            extensions=(".spvasm",),
            load_lexer_parser=_load_spirv,
            reverse_codegen_factory=_reverse_spirv,
            aliases=("spirv", "spv"),
        )
    )
    _register_unsupported_extension(".spv", BINARY_SPIRV_UNSUPPORTED_MESSAGE)
    _register_unsupported_extension(".spirv", BINARY_SPIRV_UNSUPPORTED_MESSAGE)
    for ext in (".air", ".metallib"):
        _register_unsupported_extension(ext, METAL_BINARY_UNSUPPORTED_MESSAGE)
    for ext in (".cso", ".dxbc", ".dxil"):
        _register_unsupported_extension(ext, DIRECTX_BINARY_UNSUPPORTED_MESSAGE)
    for ext in (".ptx", ".cubin", ".fatbin"):
        _register_unsupported_extension(ext, CUDA_ARTIFACT_UNSUPPORTED_MESSAGE)
    _register_unsupported_extension(".hsaco", HIP_ARTIFACT_UNSUPPORTED_MESSAGE)
    _register(
        SourceSpec(
            name="wgsl",
            extensions=(".wgsl",),
            load_lexer_parser=_load_wgsl,
            reverse_codegen_factory=_reverse_wgsl,
            aliases=("wgsl", "webgpu"),
        )
    )
    _register_unsupported_extension(".wesl", WGSL_SOURCE_UNSUPPORTED_MESSAGE)
    _register(
        SourceSpec(
            name="mojo",
            extensions=(".mojo",),
            load_lexer_parser=_load_mojo,
            reverse_codegen_factory=_reverse_mojo,
            aliases=("mojo",),
        )
    )
    _register(
        SourceSpec(
            name="rust",
            extensions=(".rs", ".rust"),
            load_lexer_parser=_load_rust,
            reverse_codegen_factory=_reverse_rust,
            aliases=("rust", "rs"),
        )
    )
    _register(
        SourceSpec(
            name="cuda",
            extensions=(".cu", ".cuh", ".cuda"),
            load_lexer_parser=_load_cuda,
            reverse_codegen_factory=_reverse_cuda,
            aliases=("cuda", "cu"),
        )
    )
    _register(
        SourceSpec(
            name="hip",
            extensions=(".hip",),
            load_lexer_parser=_load_hip,
            reverse_codegen_factory=_reverse_hip,
            aliases=("hip",),
        )
    )
    _register(
        SourceSpec(
            name="opencl",
            extensions=(".cl", ".opencl"),
            load_lexer_parser=_load_opencl,
            reverse_codegen_factory=_reverse_opencl,
            aliases=("opencl", "cl"),
        )
    )
