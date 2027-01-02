"""Reading a source file as CrossGL text, once for all who ask for the same file.

A project reads each of its files for its specialization constants and again for the artifact, and the artifacts of
two targets often start from the same text. What the importer writes is a function of the text, the files that its
includes can reach, the macros and the options that the frontend takes, so an equal request gets the text of the
first one. The project package finds the reachable files, refuses to reuse anything it cannot tell exactly, and gives
its store to :func:`share_imports` when it is loaded. A translation of a single file does without.
"""

from .default_arguments import lower_default_arguments

__all__ = ["imported_crossgl", "share_imports"]

_STORES = []


def share_imports(store):
    """Ask ``store`` for each import from now on: it takes the arguments of an import and ``produce``, which runs it."""
    _STORES[:] = [store]


def generate_import(importer, program, language):
    """Apply the same source checks for CrossGL output and imports for a target."""
    lower_default_arguments(program, language)
    if language not in {"cuda", "hip"}:
        return importer.generate(program)

    from ..backend.CUDA.host_diagnostics import HostOperations

    operations = HostOperations(program, language)
    importer.host_operations = operations
    code = importer.generate(program)
    operations.check(importer)
    return code


def imported_crossgl(
    source_spec,
    source,
    *,
    file_path,
    include_paths=None,
    defines=None,
    source_options=None,
    target=None,
    ast=None,
    whole_program=False,
):
    """The CrossGL text of ``source``, or None for a language without an importer.

    ``target`` is the language to write next, which Slang and OpenCL C round trips can use. ``ast`` is the parsed source of a
    caller that has read it already; the importer changes it. Only when the caller needs every
    kernel may a trap in any one of them reject the translation before import finishes.
    """
    if source_spec.reverse_codegen_factory is None:
        return None
    options = source_spec.frontend_source_options(source_options)
    # A device trap can stop an import early. It never changes the text we
    # cache. A cache hit goes through the same check on the CrossGL tree.
    kernel_target = (
        target if whole_program and source_spec.name in {"cuda", "hip"} else None
    )
    # Keep work-item queries and AMD scheduling hints on native round trips.
    # Other destinations can still share the portable import.
    native = source_spec.name == target and target in {"opencl", "mojo"}
    if source_spec.name != "slang" and not native:
        target = None

    def produce():
        program = ast
        if program is None:
            program = source_spec.parse(
                source,
                file_path=file_path,
                include_paths=include_paths,
                defines=defines,
                source_options=options,
            )
        importer = source_spec.create_reverse_codegen(options)
        if importer is None:
            return None
        if target is not None:
            importer.target = target
        if kernel_target is not None:
            importer.whole_program_target = kernel_target
        return generate_import(importer, program, source_spec.name)

    if not _STORES:
        return produce()
    return _STORES[0](
        source_spec,
        source,
        file_path=file_path,
        include_paths=include_paths or (),
        defines=defines or {},
        source_options=options,
        target=target,
        produce=produce,
    )
