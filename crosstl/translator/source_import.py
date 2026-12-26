"""Reading a source file as CrossGL text, once for all who ask for the same file.

A project reads each of its files for its specialization constants and again for the artifact, and the artifacts of
two targets often start from the same text. What the importer writes is a function of the text, the files that its
includes can reach, the macros and the options that the frontend takes, so an equal request gets the text of the
first one. ``SourceClosureMemo`` finds the reachable files and refuses to reuse anything it cannot tell exactly.
"""

from .default_arguments import lower_default_arguments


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
):
    """The CrossGL text of ``source``, or None for a language without an importer.

    ``target`` is the language to write next, which only the Slang importer looks at. ``ast`` is the parsed source of a
    caller that has read it already; the importer changes it.
    """
    if source_spec.reverse_codegen_factory is None:
        return None
    options = source_spec.frontend_source_options(source_options)
    if source_spec.name != "slang":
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
        lower_default_arguments(program)
        return importer.generate(program)

    from ..project.source_closure_memo import memoized_crossgl_import

    return memoized_crossgl_import(
        source_spec,
        source,
        file_path=file_path,
        include_paths=include_paths or (),
        defines=defines or {},
        source_options=options,
        target=target,
        produce=produce,
    )
