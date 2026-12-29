OpenCL C
========

CrossTL accepts compute kernels in ``.cl`` and ``.opencl`` files.

Storage image formats
---------------------

The host chooses the channel order and data type of an OpenCL image. For
example, the same ``write_imagef`` call can store four normalized bytes in
``CL_RGBA`` with ``CL_UNORM_INT8`` or four floats in ``CL_RGBA`` with ``CL_FLOAT``.
Specify that choice when the target shader must declare a pixel format.

.. code-block:: c

    __kernel void store(__write_only image2d_t color, __write_only image2d_t count) {
        write_imagef(color, (int2)(0, 0), (float4)(0.25f, 0.5f, 0.75f, 1.0f));
        write_imageui(count, (int2)(0, 0), (uint4)(137, 23, 42, 9));
    }

For a normalized color image and a single unsigned channel, pass the
original kernel argument names and the corresponding CrossGL format names.

.. code-block:: python

    import crosstl

    shader = crosstl.translate(
        "store.cl",
        backend="glsl",
        source_options={"storage_image_formats": {"color": "rgba8", "count": "r32ui"}},
    )

The mapping applies to writable image arguments throughout the source file.
The image access function determines the component kind. For example,
``write_imageui`` requires an unsigned format. Unknown names, read-only images,
unsupported formats and incompatible component kinds stop translation.
Arguments omitted from the mapping retain their original translation.

To select the formats for one file in a project, use a source pattern.

.. code-block:: toml

    [project.source_options.opencl.source_patterns."store.cl"]
    storage_image_formats = { color = "rgba8", count = "r32ui" }
