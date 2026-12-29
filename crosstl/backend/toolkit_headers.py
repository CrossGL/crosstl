"""Headers that a source language's own toolkit supplies.

``#include "cuda_runtime.h"`` names no file of the program. A quoted header that no include directory holds is
looked for again as ``#include <cuda_runtime.h>`` ([cpp.include]/3), and the compiler finds it there. These names
tell such a header from one that is really missing.

They are the public headers of the CUDA 12 and 13 packages, CCCL, ROCm, the DirectX shader compiler, the Metal
toolchain and the Khronos OpenCL headers. Internal headers, such as those under ``detail/``, are left out: a program
is not meant to name them.
"""


def _headers(directory, names, suffix=""):
    """The names of headers in one directory, from a list of file names without their common ``suffix``."""
    return frozenset(f"{directory}{name}{suffix}" for name in names.split())


_STANDARD = (
    _headers(
        "",
        """
        algorithm any array assert.h atomic barrier bit bitset cassert ccomplex cctype cerrno
        cfenv cfloat charconv chrono cinttypes ciso646 climits clocale cmath codecvt compare
        complex complex.h concepts condition_variable coroutine csetjmp csignal cstdalign
        cstdarg cstdbool cstddef cstdint cstdio cstdlib cstring ctgmath ctime ctype.h cuchar
        cwchar cwctype deque errno.h exception execution expected fenv.h filesystem flat_map
        flat_set float.h format forward_list fstream functional future initializer_list
        inttypes.h iomanip ios iosfwd iostream iso646.h istream iterator latch limits limits.h
        list locale locale.h malloc.h map math.h mdspan memory memory.h memory_resource mutex
        new numbers numeric omp.h optional ostream print pthread.h queue random ranges ratio
        regex scoped_allocator semaphore set setjmp.h shared_mutex signal.h source_location span
        sstream stack stdalign.h stdarg.h stdatomic.h stdbool.h stddef.h stdexcept stdint.h
        stdio.h stdlib.h stdnoreturn.h stop_token streambuf string string.h string_view
        strstream syncstream system_error tgmath.h thread threads.h time.h tuple type_traits
        typeindex typeinfo uchar.h unistd.h unordered_map unordered_set utility valarray variant
        vector version wchar.h wctype.h
        """,
        "",
    )
    | _headers(
        "sys/",
        """
        stat time types
        """,
        ".h",
    )
)
_THRUST = (
    _headers(
        "thrust/",
        """
        addressof adjacent_difference advance allocate_unique binary_search complex copy count
        device_allocator device_delete device_free device_make_unique device_malloc
        device_malloc_allocator device_new device_new_allocator device_ptr device_reference
        device_vector distance equal event execution_policy extrema fill find for_each
        functional future gather generate host_vector inner_product limits logical memory merge
        mismatch optional pair partition per_device_resource random reduce remove replace
        reverse scan scatter sequence set_operations shuffle sort swap system_error tabulate
        transform transform_reduce transform_scan tuple uninitialized_copy uninitialized_fill
        unique universal_allocator universal_ptr universal_vector version zip_function
        """,
        ".h",
    )
    | _headers(
        "thrust/async/",
        """
        copy for_each reduce scan sort transform
        """,
        ".h",
    )
    | _headers(
        "thrust/iterator/",
        """
        constant_iterator counting_iterator discard_iterator iterator_adaptor
        iterator_categories iterator_facade iterator_traits iterator_traversal_tags
        offset_iterator permutation_iterator retag reverse_iterator shuffle_iterator
        strided_iterator tabulate_output_iterator transform_input_output_iterator
        transform_iterator transform_output_iterator zip_iterator
        """,
        ".h",
    )
    | _headers(
        "thrust/mr/",
        """
        allocator device_memory_resource disjoint_pool disjoint_sync_pool disjoint_tls_pool
        fancy_pointer_resource host_memory_resource memory_resource new polymorphic_adaptor pool
        pool_options sync_pool tls_pool universal_memory_resource validator
        """,
        ".h",
    )
    | _headers(
        "thrust/random/",
        """
        discard_block_engine linear_congruential_engine linear_feedback_shift_engine
        normal_distribution subtract_with_carry_engine uniform_int_distribution
        uniform_real_distribution xor_combine_engine
        """,
        ".h",
    )
    | _headers(
        "thrust/system/",
        """
        error_code.h system_error.h
        """,
        "",
    )
    | _headers(
        "thrust/system/cpp/",
        """
        execution_policy memory memory_resource pointer vector
        """,
        ".h",
    )
    | _headers(
        "thrust/system/cuda/",
        """
        config error execution_policy future memory memory_resource pointer vector
        """,
        ".h",
    )
    | _headers(
        "thrust/system/omp/",
        """
        execution_policy memory memory_resource pointer vector
        """,
        ".h",
    )
    | _headers(
        "thrust/system/tbb/",
        """
        execution_policy memory memory_resource pointer vector
        """,
        ".h",
    )
    | _headers(
        "thrust/type_traits/",
        """
        integer_sequence is_contiguous_iterator is_execution_policy
        is_operator_less_or_greater_function_object is_operator_plus_function_object
        is_trivially_relocatable logical_metafunctions remove_cvref unwrap_contiguous_iterator
        void_t
        """,
        ".h",
    )
)
CUDA_HEADERS = (
    _STANDARD
    | _THRUST
    | (
        _headers(
            "",
            """
        builtin_types channel_descriptor common_functions cooperative_groups cuComplex cublas
        cublasLt cublasXt cublas_api cublas_v2 cuda cudaEGL cudaEGLTypedefs cudaGL
        cudaGLTypedefs cudaProfilerTypedefs cudaTypedefs cudaVDPAU cudaVDPAUTypedefs
        cuda_awbarrier cuda_awbarrier_helpers cuda_awbarrier_primitives cuda_bf16
        cuda_device_runtime_api cuda_egl_interop cuda_fp16 cuda_fp4 cuda_fp6 cuda_fp8
        cuda_gl_interop cuda_occupancy cuda_pipeline cuda_pipeline_helpers
        cuda_pipeline_primitives cuda_runtime cuda_runtime_api cuda_stdint cuda_surface_types
        cuda_texture_types cuda_tf32 cuda_tile cuda_vdpau_interop cudalibxt cudart_platform
        cufft cufftXt cufft_device cufftw cupti cupti_activity cupti_activity_deprecated
        cupti_callbacks cupti_checkpoint cupti_common cupti_driver_cbid cupti_events
        cupti_metrics cupti_nvtx_cbid cupti_pcsampling cupti_pcsampling_util cupti_pmsampling
        cupti_profiler_host cupti_profiler_target cupti_range_profiler cupti_result
        cupti_runtime_cbid cupti_sass_metrics cupti_target cupti_version curand curand_discrete
        curand_discrete2 curand_globals curand_kernel curand_lognormal curand_mrg32k3a
        curand_mtgp32 curand_mtgp32_host curand_mtgp32_kernel curand_mtgp32dc_p_11213
        curand_normal curand_normal_static curand_philox4x32_x curand_poisson curand_precalc
        curand_uniform cusolverDn cusolverMg cusolverRf cusolverSp cusolverSp_LOWLEVEL_PREVIEW
        cusolver_common cusparse cusparse_v2 device_atomic_functions device_double_functions
        device_functions device_launch_parameters device_types driver_functions driver_types
        fatbinary_section host_config host_defines library_types math_constants math_functions
        mma npp nppcore nppdefs nppi nppi_arithmetic_and_logical_operations
        nppi_color_conversion nppi_data_exchange_and_initialization nppi_filtering_functions
        nppi_geometry_transforms nppi_linear_transforms nppi_morphological_operations
        nppi_statistics_functions nppi_support_functions nppi_threshold_and_compare_operations
        npps npps_arithmetic_and_logical_operations npps_conversion_functions
        npps_filtering_functions npps_initialization npps_statistics_functions
        npps_support_functions nppworkspace nvPTXCompiler nvblas nvjpeg nvml nvvm
        sm_20_atomic_functions sm_20_intrinsics sm_30_intrinsics sm_32_atomic_functions
        sm_32_intrinsics sm_35_atomic_functions sm_35_intrinsics sm_60_atomic_functions
        sm_61_intrinsics surface_functions surface_indirect_functions surface_types
        texture_fetch_functions texture_indirect_functions texture_types vector_functions
        vector_types
        """,
            ".h",
        )
        | _headers(
            "",
            """
        cuda_bf16.hpp cuda_fp16.hpp cuda_fp4.hpp cuda_fp6.hpp cuda_fp8.hpp
        device_atomic_functions.hpp sm_20_atomic_functions.hpp sm_20_intrinsics.hpp
        sm_30_intrinsics.hpp sm_32_atomic_functions.hpp sm_32_intrinsics.hpp
        sm_60_atomic_functions.hpp sm_61_intrinsics.hpp vector_functions.hpp
        """,
            "",
        )
        | _headers(
            "cooperative_groups/",
            """
        memcpy_async reduce scan
        """,
            ".h",
        )
        | _headers(
            "crt/",
            """
        common_functions cuda_tile cudacc_ext device_double_functions device_fp128_functions
        device_functions func_macro host_config host_defines host_runtime math_functions mma
        sm_100_rt sm_70_rt sm_80_rt sm_90_rt storage_class
        """,
            ".h",
        )
        | _headers(
            "crt/",
            """
        device_double_functions.hpp device_functions.hpp math_functions.hpp mma.hpp
        sm_100_rt.hpp sm_70_rt.hpp sm_80_rt.hpp sm_90_rt.hpp
        """,
            "",
        )
        | _headers(
            "cub/",
            """
        config cub util_allocator util_arch util_compiler util_cpp_dialect util_debug
        util_deprecated util_device util_macro util_math util_namespace util_policy_wrapper_t
        util_ptx util_temporary_storage util_type util_vsmem version
        """,
            ".cuh",
        )
        | _headers(
            "cub/agent/",
            """
        agent_adjacent_difference agent_batch_memcpy agent_batched_topk agent_find
        agent_find_bound_sorted_values agent_for agent_histogram agent_merge agent_merge_sort
        agent_radix_sort_downsweep agent_radix_sort_histogram agent_radix_sort_onesweep
        agent_radix_sort_upsweep agent_reduce agent_reduce_by_key agent_rle agent_scan
        agent_scan_by_key agent_segment_fixup agent_segmented_radix_sort agent_select_if
        agent_spmv_orig agent_sub_warp_merge_sort agent_three_way_partition agent_topk
        agent_unique_by_key single_pass_scan_operators
        """,
            ".cuh",
        )
        | _headers(
            "cub/block/",
            """
        block_adjacent_difference block_discontinuity block_exchange block_histogram block_load
        block_load_to_shared block_merge_sort block_radix_rank block_radix_sort
        block_raking_layout block_reduce block_run_length_decode block_scan block_shuffle
        block_store block_topk radix_rank_sort_operations
        """,
            ".cuh",
        )
        | _headers(
            "cub/device/",
            """
        device_adjacent_difference device_batched_topk device_copy device_find device_for
        device_histogram device_memcpy device_merge device_merge_sort device_partition
        device_radix_sort device_reduce device_run_length_encode device_scan
        device_segmented_radix_sort device_segmented_reduce device_segmented_scan
        device_segmented_sort device_select device_spmv device_topk device_transform
        """,
            ".cuh",
        )
        | _headers(
            "cub/grid/",
            """
        grid_barrier grid_even_share grid_mapping grid_queue
        """,
            ".cuh",
        )
        | _headers(
            "cub/host/",
            """
        mutex.cuh
        """,
            "",
        )
        | _headers(
            "cub/iterator/",
            """
        arg_index_input_iterator cache_modified_input_iterator cache_modified_output_iterator
        constant_input_iterator counting_input_iterator discard_output_iterator
        tex_obj_input_iterator transform_input_iterator
        """,
            ".cuh",
        )
        | _headers(
            "cub/thread/",
            """
        thread_load thread_operators thread_reduce thread_scan thread_search thread_simd
        thread_sort thread_store
        """,
            ".cuh",
        )
        | _headers(
            "cub/warp/",
            """
        warp_exchange warp_load warp_merge_sort warp_reduce warp_reduce_batched warp_scan
        warp_store warp_utils
        """,
            ".cuh",
        )
        | _headers(
            "cuda/",
            """
        access_property algorithm annotated_ptr argument atomic barrier bit buffer cmath devices
        discard_memory execution execution.determinism.h execution.guarantee.h
        execution.output_ordering.h execution.policy.h execution.require.h execution.tie_break.h
        execution.tune.h functional hierarchy iterator latch launch mdspan memory memory_pool
        memory_resource numeric pipeline ptx random semaphore stream stream_ref tma type_traits
        utility version warp work_stealing
        """,
            "",
        )
        | _headers(
            "cuda/std/",
            """
        algorithm.adjacent_find algorithm.all_of algorithm.any_of algorithm.binary_search
        algorithm.clamp algorithm.copy algorithm.copy_backward algorithm.copy_if
        algorithm.copy_n algorithm.count algorithm.count_if algorithm.equal
        algorithm.equal_range algorithm.fill algorithm.fill_n algorithm.find algorithm.find_end
        algorithm.find_first_of algorithm.find_if algorithm.find_if_not algorithm.for_each
        algorithm.for_each_n algorithm.generate algorithm.generate_n algorithm.includes
        algorithm.is_heap algorithm.is_heap_until algorithm.is_partitioned
        algorithm.is_permutation algorithm.is_sorted algorithm.is_sorted_until
        algorithm.iter_swap algorithm.lexicographical_compare algorithm.lower_bound
        algorithm.make_heap algorithm.max algorithm.max_element algorithm.merge algorithm.min
        algorithm.min_element algorithm.minmax algorithm.minmax_element algorithm.mismatch
        algorithm.move algorithm.move_backward algorithm.next_permutation algorithm.none_of
        algorithm.partial_sort algorithm.partial_sort_copy algorithm.partition
        algorithm.partition_copy algorithm.partition_point algorithm.pop_heap
        algorithm.prev_permutation algorithm.push_heap algorithm.ranges.find_if
        algorithm.ranges.find_if_not algorithm.ranges.for_each algorithm.ranges.for_each_n
        algorithm.ranges.min algorithm.ranges.min_element algorithm.remove algorithm.remove_copy
        algorithm.remove_copy_if algorithm.remove_if algorithm.replace algorithm.replace_copy
        algorithm.replace_copy_if algorithm.replace_if algorithm.reverse algorithm.reverse_copy
        algorithm.rotate algorithm.rotate_copy algorithm.sample algorithm.search
        algorithm.search_n algorithm.set_difference algorithm.set_intersection
        algorithm.set_symmetric_difference algorithm.set_union algorithm.shift_left
        algorithm.shift_right algorithm.shuffle algorithm.sort_heap algorithm.swap_ranges
        algorithm.transform algorithm.unique algorithm.unique_copy algorithm.upper_bound
        """,
            ".h",
        )
        | _headers(
            "cuda/std/",
            """
        algorithm array atomic barrier bit bitset cassert ccomplex cfloat charconv chrono
        climits cmath complex concepts cstddef cstdint cstdlib cstring ctime execution expected
        functional initializer_list inplace_vector iterator latch limits linalg mdspan memory
        numbers numeric optional random ranges ratio semaphore source_location span string_view
        tuple type_traits utility variant version
        """,
            "",
        )
        | _headers(
            "nv/",
            """
        target
        """,
            "",
        )
        | _headers(
            "nvtx3/",
            """
        nvToolsExt nvToolsExtCounters nvToolsExtCuda nvToolsExtCudaRt nvToolsExtMem
        nvToolsExtMemCudaRt nvToolsExtOpenCL nvToolsExtPayload nvToolsExtPayloadHelper
        nvToolsExtSemanticsCorrelation nvToolsExtSemanticsCounters nvToolsExtSemanticsScope
        nvToolsExtSemanticsTime nvToolsExtSync
        """,
            ".h",
        )
        | _headers(
            "nvtx3/",
            """
        nvtx3.hpp
        """,
            "",
        )
    )
)
HIP_HEADERS = (
    _STANDARD
    | _THRUST
    | (
        _headers(
            "hip/",
            """
        channel_descriptor device_functions driver_types hip_bf16 hip_bfloat16 hip_common
        hip_complex hip_cooperative_groups hip_deprecated hip_ext hip_ext_ocp hip_fp16 hip_fp4
        hip_fp6 hip_fp8 hip_gl_interop hip_hcc hip_math_constants hip_profile hip_runtime
        hip_runtime_api hip_texture_types hip_vector_types hiprtc library_types linker_types
        math_functions surface_types texture_types
        """,
            ".h",
        )
        | _headers(
            "hip/cooperative_groups/",
            """
        hip_reduce hip_scan memcpy_async
        """,
            ".h",
        )
        | _headers(
            "hipblas/",
            """
        exceptions.hpp hipblas.h
        """,
            "",
        )
        | _headers(
            "hipcub/",
            """
        config hipcub tuple util_allocator util_deprecated util_device util_macro util_ptx
        util_temporary_storage util_type
        """,
            ".hpp",
        )
        | _headers(
            "hipcub/agent/",
            """
        single_pass_scan_operators.hpp
        """,
            "",
        )
        | _headers(
            "hipcub/block/",
            """
        block_adjacent_difference block_discontinuity block_exchange block_histogram block_load
        block_merge_sort block_radix_rank block_radix_sort block_raking_layout block_reduce
        block_run_length_decode block_scan block_shuffle block_store radix_rank_sort_operations
        """,
            ".hpp",
        )
        | _headers(
            "hipcub/device/",
            """
        device_adjacent_difference device_copy device_for device_histogram device_memcpy
        device_merge device_merge_sort device_partition device_radix_sort device_reduce
        device_run_length_encode device_scan device_segmented_radix_sort device_segmented_reduce
        device_segmented_sort device_select device_spmv device_transform
        """,
            ".hpp",
        )
        | _headers(
            "hipcub/grid/",
            """
        grid_barrier grid_even_share grid_mapping grid_queue
        """,
            ".hpp",
        )
        | _headers(
            "hipcub/iterator/",
            """
        arg_index_input_iterator cache_modified_input_iterator cache_modified_output_iterator
        constant_input_iterator counting_input_iterator discard_output_iterator
        tex_obj_input_iterator transform_input_iterator
        """,
            ".hpp",
        )
        | _headers(
            "hipcub/thread/",
            """
        thread_load thread_operators thread_reduce thread_scan thread_search thread_sort
        thread_store
        """,
            ".hpp",
        )
        | _headers(
            "hipcub/warp/",
            """
        warp_exchange warp_load warp_merge_sort warp_reduce warp_scan warp_store
        """,
            ".hpp",
        )
        | _headers(
            "hipfft/",
            """
        hipfft hipfftMp hipfftXt hipfftw hiplibxt
        """,
            ".h",
        )
        | _headers(
            "hiprand/",
            """
        hiprand hiprand_kernel hiprand_kernel_nvcc hiprand_kernel_rocm hiprand_mtgp32_host
        hiprand_nvcc hiprand_rocm
        """,
            ".h",
        )
        | _headers(
            "hiprand/",
            """
        hiprand.hpp
        """,
            "",
        )
        | _headers(
            "hipsolver/",
            """
        exceptions extern lib_macros utility
        """,
            ".hpp",
        )
        | _headers(
            "hipsolver/",
            """
        hipsolver.h
        """,
            "",
        )
        | _headers(
            "hipsparse/",
            """
        hipsparse hipsparse-auxiliary hipsparse-bfloat16 hipsparse-float16
        hipsparse-generic-auxiliary hipsparse-generic-types hipsparse-types
        """,
            ".h",
        )
        | _headers(
            "rocprim/",
            """
        common config functional intrinsics iterator rocprim type_traits type_traits_functions
        types
        """,
            ".hpp",
        )
        | _headers(
            "rocprim/block/",
            """
        block_adjacent_difference block_discontinuity block_exchange block_histogram block_load
        block_load_func block_radix_rank block_radix_sort block_reduce block_run_length_decode
        block_scan block_shuffle block_sort block_store block_store_func config
        """,
            ".hpp",
        )
        | _headers(
            "rocprim/device/",
            """
        config_types device_adjacent_difference device_adjacent_difference_config
        device_adjacent_find device_adjacent_find_config device_binary_search
        device_binary_search_config device_copy device_copy_config device_find_end
        device_find_first_of device_find_first_of_config device_histogram
        device_histogram_config device_memcpy device_memcpy_config device_merge
        device_merge_config device_merge_inplace device_merge_inplace_config device_merge_sort
        device_merge_sort_config device_nth_element device_nth_element_config
        device_partial_sort device_partial_sort_config device_partition device_partition_config
        device_radix_sort device_radix_sort_config device_reduce device_reduce_by_key
        device_reduce_by_key_config device_reduce_config device_run_length_encode
        device_run_length_encode_config device_scan device_scan_by_key device_scan_by_key_config
        device_scan_config device_search device_search_config device_search_n
        device_search_n_config device_segmented_radix_sort device_segmented_radix_sort_config
        device_segmented_reduce device_segmented_reduce_config device_segmented_scan
        device_segmented_topk device_segmented_topk_air_config device_select device_topk
        device_topk_config device_transform device_transform_config
        """,
            ".hpp",
        )
        | _headers(
            "rocprim/intrinsics/",
            """
        arch atomic bit thread warp warp_shuffle
        """,
            ".hpp",
        )
        | _headers(
            "rocprim/iterator/",
            """
        arg_index_iterator constant_iterator counting_iterator discard_iterator
        predicate_iterator reverse_iterator texture_cache_iterator transform_iterator
        transform_output_iterator zip_iterator
        """,
            ".hpp",
        )
        | _headers(
            "rocprim/thread/",
            """
        radix_key_codec thread_copy thread_load thread_operators thread_reduce thread_scan
        thread_search thread_store
        """,
            ".hpp",
        )
        | _headers(
            "rocprim/types/",
            """
        double_buffer future_value integer_sequence key_value_pair tuple uninitialized_array
        """,
            ".hpp",
        )
        | _headers(
            "rocprim/warp/",
            """
        warp_exchange warp_load warp_reduce warp_scan warp_sort warp_sort_stable warp_store
        """,
            ".hpp",
        )
        | _headers(
            "rocrand/",
            """
        rocrand rocrand_common rocrand_discrete rocrand_discrete_types rocrand_kernel
        rocrand_lfsr113 rocrand_lfsr113_precomputed rocrand_log_normal rocrand_mrg31k3p
        rocrand_mrg31k3p_precomputed rocrand_mrg32k3a rocrand_mrg32k3a_precomputed
        rocrand_mt19937_precomputed rocrand_mtgp32 rocrand_mtgp32_11213 rocrand_normal
        rocrand_philox4x32_10 rocrand_poisson rocrand_scrambled_sobol32
        rocrand_scrambled_sobol32_constants rocrand_scrambled_sobol32_precomputed
        rocrand_scrambled_sobol64 rocrand_scrambled_sobol64_constants
        rocrand_scrambled_sobol64_precomputed rocrand_sobol32 rocrand_sobol32_precomputed
        rocrand_sobol64 rocrand_sobol64_precomputed rocrand_threefry2_impl
        rocrand_threefry2x32_20 rocrand_threefry2x64_20 rocrand_threefry4_impl
        rocrand_threefry4x32_20 rocrand_threefry4x64_20 rocrand_threefry_common rocrand_uniform
        rocrand_xorwow rocrand_xorwow_precomputed rocrandapi
        """,
            ".h",
        )
        | _headers(
            "rocrand/",
            """
        rocrand.hpp
        """,
            "",
        )
    )
)
HLSL_HEADERS = (
    _headers(
        "dx/",
        """
        linalg.h
        """,
        "",
    )
    | _headers(
        "vk/",
        """
        opcode_selector.h spirv.h
        """,
        "",
    )
    | _headers(
        "vk/khr/",
        """
        cooperative_matrix.h cooperative_matrix.impl
        """,
        "",
    )
)
METAL_HEADERS = _STANDARD | (
    _headers(
        "",
        """
        TargetConditionals.h metal_array metal_assert metal_atomic metal_command_buffer
        metal_common metal_compute metal_config metal_curves metal_extended_vector
        metal_functional metal_geometric metal_graphics metal_imageblocks metal_initializer_list
        metal_integer metal_interpolate metal_limits metal_logging metal_math metal_matrix
        metal_mesh metal_numeric metal_pack metal_packed_vector metal_pixel metal_quadgroup
        metal_raytracing metal_relational metal_simdgroup metal_simdgroup_matrix metal_stdlib
        metal_tensor metal_tessellation metal_texture metal_type_traits metal_types
        metal_types.h metal_uniform metal_utility metal_visible_function_table
        """,
        "",
    )
    | _headers(
        "CoreImage/",
        """
        CIKernelMetalLib.h CoreImage.h
        """,
        "",
    )
    | _headers(
        "MetalPerformancePrimitives/",
        """
        MPPTensorOpsConvolution2d MPPTensorOpsMatMul2d MetalPerformancePrimitives
        """,
        ".h",
    )
    | _headers(
        "RealityKit/",
        """
        RealityKit.h
        """,
        "",
    )
    | _headers(
        "SceneKit/",
        """
        scn_metal
        """,
        "",
    )
    | _headers(
        "metal/",
        """
        metal_array metal_assert metal_atomic metal_command_buffer metal_common metal_compute
        metal_config metal_curves metal_extended_vector metal_functional metal_geometric
        metal_graphics metal_imageblocks metal_initializer_list metal_integer metal_interpolate
        metal_limits metal_logging metal_math metal_matrix metal_mesh metal_numeric metal_pack
        metal_packed_vector metal_pixel metal_quadgroup metal_raytracing metal_relational
        metal_simdgroup metal_simdgroup_matrix metal_stdlib metal_tensor metal_tessellation
        metal_texture metal_type_traits metal_types metal_uniform metal_utility
        metal_visible_function_table
        """,
        "",
    )
    | _headers(
        "simd/",
        """
        base common conversion geometry logic math matrix matrix_types packed quaternion simd
        types vector vector_make vector_types
        """,
        ".h",
    )
)
OPENCL_HEADERS = (
    _headers(
        "",
        """
        opencl-c-base.h opencl-c.h
        """,
        "",
    )
    | _headers(
        "CL/",
        """
        cl cl_d3d10 cl_d3d11 cl_dx9_media_sharing cl_dx9_media_sharing_intel cl_egl cl_ext
        cl_ext_intel cl_function_types cl_gl cl_gl_ext cl_half cl_icd cl_layer cl_platform
        cl_va_api_media_sharing_intel cl_version opencl
        """,
        ".h",
    )
    | _headers(
        "CL/",
        """
        cl2.hpp opencl.hpp
        """,
        "",
    )
)
