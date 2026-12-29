CrossGL AST
===========

The canonical AST in ``crosstl.translator.ast`` is the contract between the
CrossGL frontend and target code generators.

Program nodes
-------------

``ShaderNode`` is the root object. It groups shader stages, structs, functions,
global variables, constants, imports, preprocessors, and constant buffers.

``StageNode`` represents a pipeline stage such as vertex, fragment, compute,
mesh, task, ray-tracing stages, or a D3D12 work-graph ``node`` (see
``crosstl.translator.semantics.work_graph_nodes``). Each stage points at an entry-point
``FunctionNode`` and can carry execution metadata such as workgroup size.

Type nodes
----------

The type system is represented with ``TypeNode`` subclasses:

.. list-table::
   :header-rows: 1

   * - Node
     - Purpose
   * - ``PrimitiveType``
     - Scalar values such as ``float``, ``int``, ``uint``, and ``bool``
   * - ``VectorType``
     - Fixed-width vector values such as ``vec3`` or ``uvec4``
   * - ``MatrixType``
     - Matrix values such as ``mat4`` and rectangular matrix forms
   * - ``CooperativeMatrixType``
     - Matrix values distributed across a subgroup or other execution scope
   * - ``ArrayType``
     - Static or dynamic arrays. ``T a[2][3]`` is an array of 2 arrays of 3 ``T``,
       ``ArrayType(ArrayType(T, 3), 2)``: the first suffix is the outermost dimension
   * - ``NamedType``
     - User-defined and backend resource types
   * - ``GenericType``
     - Generic type parameters and constraints

Cooperative matrix fragment contracts
-------------------------------------

``CooperativeMatrixType`` keeps logical matrix metadata separate from the
lane-local fragment contract. The canonical CrossGL spelling accepts the
following ordered arguments::

   CooperativeMatrix<
       element_type,
       rows,
       columns,
       scope,
       use,
       memory_layout,
       fragment_layout,
       subgroup_size,
       elements_per_lane,
       fragment_provenance,
       fragment_mapping,
       fragment_mapping_provenance
   >

The first three arguments are required. Existing three- through six-argument
forms remain valid; omitted fragment fields are ``unspecified``. A concrete
``dense`` or ``metal_thread_elements`` layout must satisfy
``rows * columns == subgroup_size * elements_per_lane``. Other layout labels
may describe an opaque source profile and remain fail-closed until a target
implements that profile.

``fragment_provenance`` records how the frontend proved the fragment contract;
it is not a target capability or a substitute for a coordinate mapping. Metal
whole-fragment ``thread_elements()`` reference views use the
``metal_thread_elements`` layout and expand to ordered
``cooperative_matrix_element`` operations. Incompatible component types,
dependent widths, and conflicting fragment contracts produce structured
diagnostics instead of ordinary casts.

``fragment_mapping`` identifies an exact, source-neutral mapping from each
``(lane, lane_element)`` pair to a logical ``(row, column)`` coordinate.
``fragment_mapping_provenance`` records the source declaration, project
profile, or characterized environment that selected it. A mapping name is
usable for target lowering only when its complete shape, subgroup width, and
lane-coordinate table are registered. Unknown names round-trip as opaque
metadata and remain fail-closed.

The built-in ``tile_4x4_row_pair`` profile describes an 8x8 matrix distributed
over 32 lanes with two adjacent columns per lane inside row-major 4x4 tiles.
The profile name describes the coordinate mapping rather than a source backend
or repository. Frontends must prove that a source fragment uses this mapping;
the ``metal_thread_elements`` identity and a 32-by-2 element count alone do not
select it.

A matrix whose fragment fields are all ``unspecified`` and whose elements are
only reached through whole-matrix operations needs no mapping. Targets without
subgroup matrices get it as a structure of its elements.

Declaration nodes
-----------------

Structs, enum variants, functions, parameters, variables, constants, generic
parameters, and attributes each have dedicated node classes. Code generators
use these nodes to preserve semantics such as bindings, qualifiers, generic
arguments, and stage annotations.

A ``StructMemberNode`` with a ``bit_width`` is a bit-field, written as in C++:
``uint low : 5;``, or ``uint : 3;`` for bits without a name. A width that is
not a number needs parentheses, ``uint low : (WIDTH);``. Bit-fields fill a
word of their type from its lowest bit, a field that does not fit starts the
next word, and ``uint : 0;`` ends a word early. A ``bool`` fills 32 bits, or
one byte with ``@bit_unit(8)``, as in Metal. The ``bit_fields`` rule pass
replaces them with the words and rewrites each access as shifts and masks, so
every target stores the bytes and computes the values that DXC and slangc do.
It refuses runs that compilers lay out differently and uses that have no such
form, for example the value of ``p.low++``, with
``project.translate.bit-field-unsupported``.

A ``StructNode`` keeps the member functions a CrossGL structure declares in
``methods``. An instance method names its receiver's members and the
structure's other methods unqualified, or through ``this``; a ``static`` method
has no receiver and is called as ``Owner::name(...)``. Before code generation
the ``struct_methods`` rule pass gives every target each method as a free
function ``Owner_name`` whose first parameter is the receiver, ``inout`` when
the body may write it and ``in`` otherwise, and rewrites ``recv.name(args)``
into ``Owner_name(recv, args)``.

A concrete function marked ``@explicit_specialization(twice, float)`` replaces
the body of the generic function ``twice`` for ``T = float``, as a C++
``template <> float twice<float>(float)`` does. The parser keeps the primary's
name and the template arguments in the function's
``annotations["explicit_specialization"]``; the attribute itself is never
printed. Generators that monomorphize generics call the marked function for
every ``twice<float>`` instantiation, including ones reached only through
another generic, and Rust, whose output keeps native generics, refuses the
program with a typed diagnostic.

Statement and expression nodes
------------------------------

Statement nodes cover blocks, assignments, control flow, loops, matches,
switches, returns, breaks, and continues. Expression nodes cover literals,
identifiers, binary/unary operators, function calls, member and array access,
casts, constructors, lambdas, resource operations, wave intrinsics, ray tracing
operations, and mesh operations.

``CommaExpressionNode`` is the C comma operator, spelled ``(a, b, ...)`` in
CrossGL. Its operands run left to right and its value is the last operand's; it
is never an l-value. A trailing comma, ``(a, b,)``, keeps the tuple literal
(``ArrayLiteralNode``). C-family targets print the operator in parentheses,
SPIR-V evaluates the operands in order, WGSL hoists the discarded operands into
statements where that keeps the evaluation order, and Rust and Mojo refuse it
with a typed diagnostic.

Compatibility helpers
---------------------

The module keeps aliases such as ``CbufferNode`` and ``VectorConstructorNode``
for older backend code. ``create_legacy_shader_node`` also provides a bridge
for tests and backends that still expect the older root shape.
