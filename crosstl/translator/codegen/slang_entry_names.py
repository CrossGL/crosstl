"""Entry points that share their name with a declaration of Slang's core module.

MSL, CUDA and GLSL programs may name a kernel ``step`` or ``dot``. Slang accepts the declaration beside its own function,
but ``slangc -entry step`` and ``IModule::findEntryPointByName`` then report "no function found matching entry point name
'step'" (error E38000), so no host can select it. Such an entry point gets the suffix ``_entry``.

:data:`SLANG_CORE_NAMES` lists the names that slangc v2026.20 refuses as an entry point, scalar, vector and matrix types
aside, which no source language lets a function take.
"""

from __future__ import annotations

__all__ = ["SLANG_CORE_NAMES", "entry_name_beside_core"]

SLANG_CORE_NAMES = frozenset("""
    AcceptHitAndEndSearch Access AddressSpace AllMemoryBarrier AllMemoryBarrierWithGroupSync
    AllMemoryBarrierWithWaveSync AppendStructuredBuffer Array Atomic Buffer
    BuiltInTriangleIntersectionAttributes ByteAddressBuffer CDataLayout COMMITTED_STATUS CallShader
    CheckAccessFullyMapped Conditional ConstantBuffer ConsumeStructuredBuffer CoopVec DefaultDataLayout
    DepthTexture2D DepthTexture2DArray DepthTextureCube DepthTextureCubeArray DescriptorHandle
    DeviceMemoryBarrier DeviceMemoryBarrierWithGroupSync DifferentialPair DifferentialPtrPair DispatchMesh
    DispatchRaysDimensions DispatchRaysIndex EvaluateAttributeAtCentroid EvaluateAttributeAtSample
    EvaluateAttributeSnapped FeedbackTexture2D FeedbackTexture2DArray GeometryIndex GetAttributeAtVertex
    GetClusterID GetLssPositionsAndRadii GetRenderTargetSampleCount GetRenderTargetSamplePosition
    GroupMemoryBarrier GroupMemoryBarrierWithGroupSync GroupMemoryBarrierWithWaveSync
    HIT_KIND_TRIANGLE_BACK_FACE HIT_KIND_TRIANGLE_FRONT_FACE HitKind HitObject HitTriangleVertexPosition
    IArithmetic IComparable IDifferentiable IDifferentiableFunc IDifferentiableMutatingFunc
    IDifferentiablePtrType IFloat IFunc IInteger ILogical IMutatingFunc IgnoreHit InputPatch InstanceID
    InstanceIndex InterlockedAdd InterlockedAnd InterlockedCompareExchange
    InterlockedCompareExchangeFloatBitwise InterlockedCompareStore InterlockedCompareStoreFloatBitwise
    InterlockedExchange InterlockedMax InterlockedMin InterlockedOr InterlockedXor IsHelperLane LineStream
    MaybeReorderThread MemoryOrder NonUniformResourceIndex ObjectRayDirection ObjectRayOrigin ObjectToWorld
    ObjectToWorld3x4 ObjectToWorld4x3 Optional OutputPatch OutputVertices ParameterBlock PointStream
    PrimitiveIndex Ptr QuadAll QuadAny QuadReadAcrossDiagonal QuadReadAcrossX QuadReadAcrossY QuadReadLaneAt
    RAY_FLAG RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH RAY_FLAG_CULL_BACK_FACING_TRIANGLES
    RAY_FLAG_CULL_FRONT_FACING_TRIANGLES RAY_FLAG_CULL_NON_OPAQUE RAY_FLAG_CULL_OPAQUE
    RAY_FLAG_FORCE_NON_OPAQUE RAY_FLAG_FORCE_OMM_2_STATE RAY_FLAG_FORCE_OPAQUE RAY_FLAG_NONE
    RAY_FLAG_SKIP_CLOSEST_HIT_SHADER RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES RAY_FLAG_SKIP_TRIANGLES RWBuffer
    RWByteAddressBuffer RWStructuredBuffer RWTexture1D RWTexture1DArray RWTexture2D RWTexture2DArray
    RWTexture2DMS RWTexture2DMSArray RWTexture3D RasterizerOrderedBuffer RasterizerOrderedByteAddressBuffer
    RasterizerOrderedStructuredBuffer RasterizerOrderedTexture1D RasterizerOrderedTexture1DArray
    RasterizerOrderedTexture2D RasterizerOrderedTexture2DArray RasterizerOrderedTexture3D RayDesc RayFlags
    RayQuery RayTCurrent RayTMin RaytracingAccelerationStructure ReorderThread ReportHit
    ResourceDescriptorHeap SAMPLER_FEEDBACK_MIN_MIP Sampler1D Sampler1DArray Sampler1DArrayShadow
    Sampler1DShadow Sampler2D Sampler2DArray Sampler2DArrayShadow Sampler2DMS Sampler2DMSArray
    Sampler2DShadow Sampler3D SamplerComparisonState SamplerCube SamplerCubeArray SamplerCubeArrayShadow
    SamplerCubeShadow SamplerDescriptorHeap SamplerState ScalarDataLayout SetMeshOutputCounts
    Std140DataLayout Std430DataLayout String StructuredBuffer SubpassInput SubpassInputMS TensorView
    Texture1D Texture1DArray Texture2D Texture2DArray Texture2DMS Texture2DMSArray Texture3D TextureBuffer
    TextureCube TextureCubeArray TraceRay TriangleStream Tuple UINT WaveActiveAllEqual WaveActiveAllTrue
    WaveActiveAnyTrue WaveActiveBallot WaveActiveBitAnd WaveActiveBitOr WaveActiveBitXor WaveActiveCountBits
    WaveActiveMax WaveActiveMin WaveActiveProduct WaveActiveSum WaveBroadcastLaneAt WaveClusteredBitAnd
    WaveClusteredBitOr WaveClusteredBitXor WaveClusteredMax WaveClusteredMin WaveClusteredProduct
    WaveClusteredRotate WaveClusteredSum WaveGetActiveMask WaveGetActiveMulti WaveGetConvergedMask
    WaveGetConvergedMulti WaveGetLaneCount WaveGetLaneEqMask WaveGetLaneGeMask WaveGetLaneGtMask
    WaveGetLaneIndex WaveGetLaneLeMask WaveGetLaneLtMask WaveGetNumWaves WaveGetWaveIndex WaveIsFirstLane
    WaveMatch WaveMultiPrefixBitAnd WaveMultiPrefixBitOr WaveMultiPrefixBitXor WaveMultiPrefixCountBits
    WaveMultiPrefixExclusiveBitAnd WaveMultiPrefixExclusiveBitOr WaveMultiPrefixExclusiveBitXor
    WaveMultiPrefixExclusiveProduct WaveMultiPrefixExclusiveSum WaveMultiPrefixProduct WaveMultiPrefixSum
    WavePrefixBitAnd WavePrefixBitOr WavePrefixBitXor WavePrefixCountBits WavePrefixMax WavePrefixMin
    WavePrefixProduct WavePrefixSum WaveReadLaneAt WaveReadLaneFirst WaveRotate WaveShuffle WorkgroupCount
    WorkgroupSize WorldRayDirection WorldRayOrigin WorldToObject WorldToObject3x4 WorldToObject4x3 abort abs
    acos acosh all and any asDynamicUniform asdouble asfloat asfloat16 asin asinh asint asint16 asuint
    asuint16 atan atan2 atanh bit_cast bitfieldExtract bitfieldInsert bwd_diff ceil centroid clamp clip
    clock2x32ARB clockARB coherent column_major concat const constexpr coopVecLoad coopVecMatMulAddPacked
    coopVecMatMulPacked coopVecOuterProductAccumulate coopVecReduceSumAccumulate copysign copysign_double
    copysign_float copysign_half cos cosh cospi countbits countof cross cudaBlockDim cudaBlockIdx
    cudaThreadIdx ddx ddx_coarse ddx_fine ddy ddy_coarse ddy_fine debugBreak degrees detach determinant
    diffPair distance divide dot dot4add_i8packed dot4add_u8packed dst dyn dynamic_uniform each exp exp10
    exp2 expand export extern f16tof32 f32tof16 fabs faceforward false fdim firstbithigh firstbitlow
    floatCast floor fma fmax fmax3 fmedian3 fmin fmin3 fmod frac fract frexp fwd_diff fwidth fwidth_coarse
    fwidth_fine getRealtimeClock getRealtimeClockLow getStringHash globallycoherent groupshared highp
    hitAttributeEXT in indices inline inout int8_t4_packed internal intptr_t isfinite isinf isnan ldexp
    length lerp line lineadj linear lit loadAligned log log10 log2 lowp mad makeTuple max max3 median3
    mediump min min3 modf msad4 mul nextafter no_diff nointerpolation none nonuniform noperspective
    normalize nullptr or out override packHalf2x16 packInt4x8 packInt4x8Clamp packSnorm2x16 packSnorm4x8
    packUint4x8 packUint4x8Clamp packUnorm2x16 packUnorm4x8 pack_clamp_s8 pack_clamp_u8 pack_s8 pack_u8
    param payload pervertex point pow powr precise primitives printf private public radians rcp readonly
    reflect refract reinterpret require restrict reversebits rint round row_major rsqrt sample saturate
    select shared sign sin sincos sinh sinpi size_t smoothstep snorm sqrt static static_assert step
    storeAligned string tan tanh tanpi texture2D this transpose triangle triangleadj true trunc try
    uint8_t4_packed uintptr_t uniform unmodified unorm unpackHalf2x16ToFloat unpackHalf2x16ToHalf
    unpackInt4x8ToInt16 unpackInt4x8ToInt32 unpackSnorm2x16ToFloat unpackSnorm2x16ToHalf
    unpackSnorm4x8ToFloat unpackSnorm4x8ToHalf unpackUint4x8ToUint16 unpackUint4x8ToUint32
    unpackUnorm2x16ToFloat unpackUnorm2x16ToHalf unpackUnorm4x8ToFloat unpackUnorm4x8ToHalf unpack_s8s16
    unpack_s8s32 unpack_u8u16 unpack_u8u32 unused usesNativeSpirvDescriptorHandle usize_t vertices vk void
    volatile workgroupUniformLoad writeonly
    """.split())


def entry_name_beside_core(name, taken):
    """The name an entry point ``name`` gets, which is ``name`` unless Slang's core module declares it."""
    if name not in SLANG_CORE_NAMES:
        return name
    renamed = f"{name}_entry"
    while renamed in taken:
        renamed += "_"
    return renamed
