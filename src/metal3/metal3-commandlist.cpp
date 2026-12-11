#include "metal3-backend.h"
#include "nvrhi/nvrhi.h"
#include <Metal/Metal.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#define IR_PRIVATE_IMPLEMENTATION
#include <metal_irconverter_runtime/metal_irconverter_runtime.h>

namespace nvrhi::metal3 
{
    // taken from <metal_irconverter_runtime/metal_irconverter_runtime.h>
    // predefined bind point values for shaders converted with metal shader converter
    static constexpr uint32_t c_MscVertexBufferBindPoint = 6;
    static constexpr uint32_t c_IrDrawArgumentsBindPoint = 4;
    static constexpr uint32_t c_IrRuntimeVertexBufferCount = 31;
    static constexpr size_t c_ArgumentTablePageSize = 1024 * 1024;
    static constexpr size_t c_ArgumentTableInitialPageCount = 0;

    static_assert(sizeof(EncodedDescriptorEntry) == sizeof(IRDescriptorTableEntry),
        "EncodedDescriptorEntry must match IRDescriptorTableEntry size");
    static_assert(offsetof(EncodedDescriptorEntry, gpuVA) == offsetof(IRDescriptorTableEntry, gpuVA) &&
        offsetof(EncodedDescriptorEntry, textureViewID) == offsetof(IRDescriptorTableEntry, textureViewID) &&
        offsetof(EncodedDescriptorEntry, metadata) == offsetof(IRDescriptorTableEntry, metadata),
        "EncodedDescriptorEntry layout must match IRDescriptorTableEntry");

    struct IcbIndexedIndirectParams
    {
        uint32_t maxDrawCount = 0;
        uint32_t paramOffsetBytes = 0;
        uint32_t countOffsetBytes = 0;
        uint32_t indexType = 0;
        uint32_t indexBufferOffset = 0;
        uint32_t primitiveType = 0;
        uint32_t drawArgumentsBindPoint = c_IrDrawArgumentsBindPoint;
        uint32_t icbBaseIndex = 0;
    };

    struct GeometryIndirectParams
    {
        uint32_t drawCount = 0;
        uint32_t paramOffsetBytes = 0;
        uint32_t primitiveType = 0;
        uint32_t gsVertexSizeInBytes = 0;
        uint32_t gsMaxInputPrimitivesPerMeshThreadgroup = 0;
        uint32_t gsInstanceCount = 1;
        uint32_t indexed = 0;
        uint32_t indexType = 0;
        uint32_t indexBufferOffsetInElements = 0;
        uint64_t indexBufferAddress = 0;
    };

    struct GeometryIndirectFillState
    {
        id<MTLComputePipelineState> pipeline = nil;
    };

    struct GeometryIndexedIndirectCountParams
    {
        uint32_t maxDrawCount = 0;
        uint32_t paramOffsetBytes = 0;
        uint32_t countOffsetBytes = 0;
        uint32_t primitiveType = 0;
        uint32_t gsVertexSizeInBytes = 0;
        uint32_t gsMaxInputPrimitivesPerMeshThreadgroup = 0;
        uint32_t indexType = 0;
        uint32_t indexBufferOffsetInElements = 0;
        uint64_t indexBufferAddress = 0;
        uint32_t hasObjectArgumentTable = 0;
        uint32_t hasMeshArgumentTable = 0;
        uint32_t hasFragmentArgumentTable = 0;
        uint32_t gsInstanceCount = 1;
        uint32_t icbBaseIndex = 0;
        uint32_t pad = 0;
    };

    struct GeometryIndexedIndirectCountIcbFillState
    {
        id<MTLComputePipelineState> pipeline = nil;
        id<MTLArgumentEncoder> icbEncoder = nil;
    };

    static const GeometryIndirectFillState& getGeometryIndirectFillState(const MTL3Context& context)
    {
        static std::mutex mutex;
        static GeometryIndirectFillState state;
        static bool attempted = false;

        std::lock_guard<std::mutex> lock(mutex);
        if (attempted)
            return state;
        attempted = true;

        static constexpr const char* source = R"(
            #include <metal_stdlib>
            using namespace metal;

            struct DrawIndirectArguments
            {
                uint vertexCount;
                uint instanceCount;
                uint startVertexLocation;
                uint startInstanceLocation;
            };

            struct DrawIndexedIndirectArguments
            {
                uint indexCount;
                uint instanceCount;
                uint startIndexLocation;
                int baseVertexLocation;
                uint startInstanceLocation;
            };

            // CPU-written constants shared by the non-indexed and indexed paths.
            // They describe how to read NVRHI's D3D-style indirect args and how
            // to configure IRRuntime geometry shader emulation for each draw.
            struct GeometryIndirectParams
            {
                uint drawCount;
                uint paramOffsetBytes;
                uint primitiveType;
                uint gsVertexSizeInBytes;
                uint gsMaxInputPrimitivesPerMeshThreadgroup;
                uint gsInstanceCount;
                uint indexed;
                uint indexType;
                uint indexBufferOffsetInElements;
                ulong indexBufferAddress;
            };

            struct IRRuntimeDrawArgument
            {
                uint vertexCountPerInstance;
                uint instanceCount;
                uint startVertexLocation;
                uint startInstanceLocation;
            };

            struct IRRuntimeDrawIndexedArgument
            {
                uint indexCountPerInstance;
                uint instanceCount;
                uint startIndexLocation;
                int baseVertexLocation;
                uint startInstanceLocation;
            };

            union IRRuntimeDrawParams
            {
                IRRuntimeDrawArgument draw;
                IRRuntimeDrawIndexedArgument drawIndexed;
            };

            // Per-draw state consumed by the generated object/mesh shader pair.
            // This is normally prepared by IRRuntime direct-draw wrappers, but
            // indirect draws need a GPU pass because the draw args live on GPU.
            struct IRRuntimeDrawInfo
            {
                ushort indexType;
                uchar primitiveTopology;
                uchar threadsPerPatch;
                ushort maxInputPrimitivesPerMeshThreadgroup;
                ushort objectThreadgroupVertexStride;
                ushort meshThreadgroupPrimitiveStride;
                ushort gsInstanceCount;
                ushort patchesPerObjectThreadgroup;
                ushort inputControlPointsPerPatch;
                ulong indexBuffer;
            };

            // Metal mesh indirect arguments. The helper writes one of these per
            // NVRHI indirect draw so the render pass can call
            // drawMeshThreadgroupsWithIndirectBuffer for each generated entry.
            struct MeshThreadgroupsIndirectArguments
            {
                uint threadgroupsPerGrid[3];
            };

            static uint primitive_vertex_count(uint primitiveType)
            {
                switch (primitiveType)
                {
                case 0: return 1;
                case 1: return 2;
                case 2: return 2;
                case 3: return 3;
                case 4: return 3;
                case 5: return 4;
                case 6: return 6;
                case 7: return 4;
                default: return 0;
                }
            }

            static uint primitive_vertex_overlap(uint primitiveType)
            {
                switch (primitiveType)
                {
                case 2: return 1;
                case 4: return 2;
                case 7: return 3;
                default: return 0;
                }
            }

            static uint min_nonzero(uint a, uint b)
            {
                return a < b ? a : b;
            }

            static IRRuntimeDrawInfo calculate_draw_info(
                uint primitiveType,
                uint gsVertexSizeInBytes,
                uint maxInputPrimitivesPerMeshThreadgroup,
                uint gsInstanceCount)
            {
                const uint primitiveVertexCount = primitive_vertex_count(primitiveType);
                const uint alignment = primitiveVertexCount;
                const uint totalPayloadBytes = 16384;
                const uint payloadBytesForMetadata = 32;
                const uint payloadBytesForVertexData = totalPayloadBytes - payloadBytesForMetadata;
                const uint maxVertexCountLimitedByPayloadMemory =
                    (((payloadBytesForVertexData / gsVertexSizeInBytes)) / alignment) * alignment;
                const uint maxMeshThreadgroupsPerObjectThreadgroup = 1024;
                const uint maxPrimCountLimitedByAmplificationRate =
                    maxMeshThreadgroupsPerObjectThreadgroup * maxInputPrimitivesPerMeshThreadgroup;
                uint maxPrimsPerObjectThreadgroup =
                    min_nonzero(maxVertexCountLimitedByPayloadMemory / primitiveVertexCount,
                        maxPrimCountLimitedByAmplificationRate);
                const uint maxThreadsPerThreadgroup = 256;
                maxPrimsPerObjectThreadgroup =
                    min_nonzero(maxPrimsPerObjectThreadgroup, maxThreadsPerThreadgroup / primitiveVertexCount);

                IRRuntimeDrawInfo info;
                info.indexType = 0;
                info.primitiveTopology = uchar(primitiveType);
                info.threadsPerPatch = uchar(primitiveVertexCount);
                info.maxInputPrimitivesPerMeshThreadgroup = ushort(maxInputPrimitivesPerMeshThreadgroup);
                info.objectThreadgroupVertexStride = ushort(maxPrimsPerObjectThreadgroup * primitiveVertexCount);
                info.meshThreadgroupPrimitiveStride = ushort(maxInputPrimitivesPerMeshThreadgroup);
                info.gsInstanceCount = ushort(gsInstanceCount);
                info.patchesPerObjectThreadgroup = ushort(maxPrimsPerObjectThreadgroup);
                info.inputControlPointsPerPatch = ushort(primitiveVertexCount);
                info.indexBuffer = 0;
                return info;
            }

            static uint3 calculate_object_threadgroup_count(
                uint vertexCount,
                ushort objectThreadgroupVertexStride,
                uint primitiveType,
                uint instanceCount)
            {
                const uint overlap = primitive_vertex_overlap(primitiveType);
                if (vertexCount <= overlap || instanceCount == 0 || objectThreadgroupVertexStride == 0)
                    return uint3(0, 0, 0);

                const uint width =
                    (vertexCount - overlap + uint(objectThreadgroupVertexStride) - 1) /
                    uint(objectThreadgroupVertexStride);
                return uint3(width, instanceCount, 1);
            }

            kernel void nvrhi_metal3_fill_geometry_indirect(
                device const uchar* indirectParams [[buffer(0)]],
                device IRRuntimeDrawInfo* drawInfos [[buffer(1)]],
                device IRRuntimeDrawParams* drawParams [[buffer(2)]],
                device MeshThreadgroupsIndirectArguments* meshIndirectArgs [[buffer(3)]],
                constant GeometryIndirectParams& params [[buffer(4)]],
                uint tid [[thread_position_in_grid]])
            {
                if (tid >= params.drawCount)
                    return;

                // Pick the right NVRHI argument layout, copy its draw fields into
                // the IRRuntime draw-param layout, and remember the vertex/index
                // count used to size the object-stage work.
                const device uchar* drawArgs = indirectParams + params.paramOffsetBytes;
                uint vertexOrIndexCount = 0;
                uint instanceCount = 0;

                IRRuntimeDrawParams runtimeParams;
                if (params.indexed != 0)
                {
                    device const DrawIndexedIndirectArguments* args =
                        reinterpret_cast<device const DrawIndexedIndirectArguments*>(drawArgs);
                    const DrawIndexedIndirectArguments a = args[tid];

                    vertexOrIndexCount = a.indexCount;
                    instanceCount = a.instanceCount;
                    runtimeParams.drawIndexed.indexCountPerInstance = a.indexCount;
                    runtimeParams.drawIndexed.instanceCount = a.instanceCount;
                    runtimeParams.drawIndexed.startIndexLocation =
                        params.indexBufferOffsetInElements + a.startIndexLocation;
                    runtimeParams.drawIndexed.baseVertexLocation = a.baseVertexLocation;
                    runtimeParams.drawIndexed.startInstanceLocation = a.startInstanceLocation;
                }
                else
                {
                    device const DrawIndirectArguments* args =
                        reinterpret_cast<device const DrawIndirectArguments*>(drawArgs);
                    const DrawIndirectArguments a = args[tid];

                    vertexOrIndexCount = a.vertexCount;
                    instanceCount = a.instanceCount;
                    runtimeParams.draw.vertexCountPerInstance = a.vertexCount;
                    runtimeParams.draw.instanceCount = a.instanceCount;
                    runtimeParams.draw.startVertexLocation = a.startVertexLocation;
                    runtimeParams.draw.startInstanceLocation = a.startInstanceLocation;
                }

                // Build the per-draw geometry-emulation metadata. Indexed draws
                // also carry the index-buffer address and Metal index type so the
                // generated mesh stage can fetch indices.
                IRRuntimeDrawInfo info = calculate_draw_info(params.primitiveType,
                    params.gsVertexSizeInBytes,
                    params.gsMaxInputPrimitivesPerMeshThreadgroup,
                    params.gsInstanceCount);
                if (params.indexed != 0)
                {
                    info.indexType = ushort(params.indexType + 1);
                    info.indexBuffer = params.indexBufferAddress;
                }

                // Convert the source vertex/index count into the mesh pipeline's
                // indirect threadgroup dimensions.
                uint3 threadgroups = calculate_object_threadgroup_count(vertexOrIndexCount,
                    info.objectThreadgroupVertexStride,
                    params.primitiveType,
                    instanceCount);

                drawInfos[tid] = info;
                drawParams[tid] = runtimeParams;
                meshIndirectArgs[tid].threadgroupsPerGrid[0] = threadgroups.x;
                meshIndirectArgs[tid].threadgroupsPerGrid[1] = threadgroups.y;
                meshIndirectArgs[tid].threadgroupsPerGrid[2] = threadgroups.z;
            }
        )";

        NSError* error = nil;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        if (@available(macOS 13.0, *))
            options.languageVersion = MTLLanguageVersion3_0;

        id<MTLLibrary> library = [context.device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                               options:options
                                                                 error:&error];
        if (!library)
        {
            std::string message = "[metal3] failed to compile geometry-indirect helper";
            if (error)
                message += std::string(": ") + [[error localizedDescription] UTF8String];
            context.error(message);
            return state;
        }

        id<MTLFunction> function = [library newFunctionWithName:@"nvrhi_metal3_fill_geometry_indirect"];
        if (!function)
        {
            context.error("[metal3] geometry-indirect helper function missing");
            return state;
        }

        state.pipeline = [context.device newComputePipelineStateWithFunction:function error:&error];
        if (!state.pipeline)
        {
            std::string message = "[metal3] failed to create geometry-indirect helper pipeline";
            if (error)
                message += std::string(": ") + [[error localizedDescription] UTF8String];
            context.error(message);
        }

        return state;
    }

    // builds a compute shader used by geometry-emulation
    // drawIndexedIndirectCount. The helper, reads NVRHI's indexed
    // indirect args plus the GPU count buffer, and writes mesh draw commands into
    // an MTLIndirectCommandBuffer. That avoids a CPU readback of the count and
    // lets converted geometry shaders replay through Metal's object/mesh path.
    static const GeometryIndexedIndirectCountIcbFillState& getGeometryIndexedIndirectCountIcbFillState(const MTL3Context& context)
    {
        static std::mutex mutex;
        static GeometryIndexedIndirectCountIcbFillState state;
        static bool attempted = false;

        std::lock_guard<std::mutex> lock(mutex);
        if (attempted)
            return state;
        attempted = true;

        static constexpr const char* source = R"(
            #include <metal_stdlib>
            using namespace metal;

            struct DrawIndexedIndirectArguments
            {
                uint indexCount;
                uint instanceCount;
                uint startIndexLocation;
                int baseVertexLocation;
                uint startInstanceLocation;
            };

            struct GeometryIndexedIndirectCountParams
            {
                uint maxDrawCount;
                uint paramOffsetBytes;
                uint countOffsetBytes;
                uint primitiveType;
                uint gsVertexSizeInBytes;
                uint gsMaxInputPrimitivesPerMeshThreadgroup;
                uint indexType;
                uint indexBufferOffsetInElements;
                ulong indexBufferAddress;
                uint hasObjectArgumentTable;
                uint hasMeshArgumentTable;
                uint hasFragmentArgumentTable;
                uint gsInstanceCount;
                uint icbBaseIndex;
                uint pad;
            };

            struct IcbArgumentBuffer
            {
                command_buffer icb [[id(0)]];
            };

            struct IRRuntimeDrawIndexedArgument
            {
                uint indexCountPerInstance;
                uint instanceCount;
                uint startIndexLocation;
                int baseVertexLocation;
                uint startInstanceLocation;
            };

            union IRRuntimeDrawParams
            {
                IRRuntimeDrawIndexedArgument drawIndexed;
            };

            struct IRRuntimeDrawInfo
            {
                ushort indexType;
                uchar primitiveTopology;
                uchar threadsPerPatch;
                ushort maxInputPrimitivesPerMeshThreadgroup;
                ushort objectThreadgroupVertexStride;
                ushort meshThreadgroupPrimitiveStride;
                ushort gsInstanceCount;
                ushort patchesPerObjectThreadgroup;
                ushort inputControlPointsPerPatch;
                ulong indexBuffer;
            };

            constant uint kIRArgumentBufferBindPoint = 2;
            constant uint kIRArgumentBufferDrawArgumentsBindPoint = 4;
            constant uint kIRArgumentBufferUniformsBindPoint = 5;

            static uint primitive_vertex_count(uint primitiveType)
            {
                switch (primitiveType)
                {
                case 0: return 1;
                case 1: return 2;
                case 2: return 2;
                case 3: return 3;
                case 4: return 3;
                case 5: return 4;
                case 6: return 6;
                case 7: return 4;
                default: return 0;
                }
            }

            static uint primitive_vertex_overlap(uint primitiveType)
            {
                switch (primitiveType)
                {
                case 2: return 1;
                case 4: return 2;
                case 7: return 3;
                default: return 0;
                }
            }

            static IRRuntimeDrawInfo calculate_draw_info(
                uint primitiveType,
                uint gsVertexSizeInBytes,
                uint maxInputPrimitivesPerMeshThreadgroup,
                uint gsInstanceCount,
                uint indexType,
                ulong indexBufferAddress)
            {
                const uint primitiveVertexCount = primitive_vertex_count(primitiveType);

                IRRuntimeDrawInfo info;
                info.indexType = ushort(indexType + 1);
                info.primitiveTopology = uchar(primitiveType);
                info.threadsPerPatch = uchar(primitiveVertexCount);
                info.maxInputPrimitivesPerMeshThreadgroup = ushort(maxInputPrimitivesPerMeshThreadgroup);
                info.objectThreadgroupVertexStride = 0;
                info.meshThreadgroupPrimitiveStride = ushort(maxInputPrimitivesPerMeshThreadgroup);
                info.gsInstanceCount = ushort(gsInstanceCount);
                info.patchesPerObjectThreadgroup = 0;
                info.inputControlPointsPerPatch = ushort(primitiveVertexCount);
                info.indexBuffer = indexBufferAddress;

                if (primitiveVertexCount == 0 ||
                    gsVertexSizeInBytes == 0 ||
                    maxInputPrimitivesPerMeshThreadgroup == 0)
                {
                    return info;
                }

                const uint alignment = primitiveVertexCount;
                const uint totalPayloadBytes = 16384;
                const uint payloadBytesForMetadata = 32;
                const uint payloadBytesForVertexData = totalPayloadBytes - payloadBytesForMetadata;
                const uint maxVertexCountLimitedByPayloadMemory =
                    (((payloadBytesForVertexData / gsVertexSizeInBytes)) / alignment) * alignment;
                const uint maxMeshThreadgroupsPerObjectThreadgroup = 1024;
                const uint maxPrimCountLimitedByAmplificationRate =
                    maxMeshThreadgroupsPerObjectThreadgroup * maxInputPrimitivesPerMeshThreadgroup;
                uint maxPrimsPerObjectThreadgroup = min(
                    maxVertexCountLimitedByPayloadMemory / primitiveVertexCount,
                    maxPrimCountLimitedByAmplificationRate);
                const uint maxThreadsPerThreadgroup = 256;
                maxPrimsPerObjectThreadgroup = min(
                    maxPrimsPerObjectThreadgroup,
                    maxThreadsPerThreadgroup / primitiveVertexCount);

                info.objectThreadgroupVertexStride = ushort(maxPrimsPerObjectThreadgroup * primitiveVertexCount);
                info.patchesPerObjectThreadgroup = ushort(maxPrimsPerObjectThreadgroup);
                return info;
            }

            static uint3 calculate_object_threadgroup_count(
                uint indexCount,
                ushort objectThreadgroupVertexStride,
                uint primitiveType,
                uint instanceCount)
            {
                const uint overlap = primitive_vertex_overlap(primitiveType);
                if (indexCount <= overlap || instanceCount == 0 || objectThreadgroupVertexStride == 0)
                    return uint3(0, 0, 0);

                const uint width =
                    (indexCount - overlap + uint(objectThreadgroupVertexStride) - 1) /
                    uint(objectThreadgroupVertexStride);
                return uint3(width, instanceCount, 1);
            }

            kernel void nvrhi_metal3_fill_geometry_indexed_indirect_count_icb(
                device const uchar* indirectParams [[buffer(0)]],
                device const uchar* rawCount [[buffer(1)]],
                device uint2* executionRange [[buffer(2)]],
                constant IcbArgumentBuffer& icbArgumentBuffer [[buffer(3)]],
                device IRRuntimeDrawInfo* drawInfos [[buffer(4)]],
                device IRRuntimeDrawParams* drawParams [[buffer(5)]],
                constant GeometryIndexedIndirectCountParams& params [[buffer(6)]],
                device const uchar* vertexBufferTable [[buffer(7)]],
                device const uchar* objectArgumentTable [[buffer(8)]],
                device const uchar* meshArgumentTable [[buffer(9)]],
                device const uchar* fragmentArgumentTable [[buffer(10)]],
                uint tid [[thread_position_in_grid]])
            {
                device const uint* countPtr = reinterpret_cast<device const uint*>(rawCount + params.countOffsetBytes);
                const uint gpuCount = min(*countPtr, params.maxDrawCount);

                // Metal executes ICB commands through a GPU-readable execution
                // range. Thread 0 converts NVRHI's count buffer into that range,
                // keeping the whole counted draw on GPU without a readback.
                if (tid == 0)
                    executionRange[0] = uint2(params.icbBaseIndex, gpuCount);

                if (tid >= gpuCount)
                    return;

                render_command command(icbArgumentBuffer.icb, params.icbBaseIndex + tid);
                command.reset();

                // Each live thread owns one D3D/NVRHI indexed indirect record.
                // The helper expands that compact draw record into the two
                // IRRuntime records consumed by the generated object/mesh stages.
                device const DrawIndexedIndirectArguments* args =
                    reinterpret_cast<device const DrawIndexedIndirectArguments*>(indirectParams + params.paramOffsetBytes);
                const DrawIndexedIndirectArguments a = args[tid];

                IRRuntimeDrawInfo info = calculate_draw_info(params.primitiveType,
                    params.gsVertexSizeInBytes,
                    params.gsMaxInputPrimitivesPerMeshThreadgroup,
                    params.gsInstanceCount,
                    params.indexType,
                    params.indexBufferAddress);

                IRRuntimeDrawParams runtimeParams;
                runtimeParams.drawIndexed.indexCountPerInstance = a.indexCount;
                runtimeParams.drawIndexed.instanceCount = a.instanceCount;
                runtimeParams.drawIndexed.startIndexLocation =
                    params.indexBufferOffsetInElements + a.startIndexLocation;
                runtimeParams.drawIndexed.baseVertexLocation = a.baseVertexLocation;
                runtimeParams.drawIndexed.startInstanceLocation = a.startInstanceLocation;

                drawInfos[tid] = info;
                drawParams[tid] = runtimeParams;

                // Zero-sized draws stay reset as no-op ICB commands.
                if (a.indexCount == 0 || a.instanceCount == 0)
                    return;

                const uint3 threadgroups = calculate_object_threadgroup_count(a.indexCount,
                    info.objectThreadgroupVertexStride,
                    params.primitiveType,
                    a.instanceCount);
                if (threadgroups.x == 0 || threadgroups.y == 0)
                    return;

                device const uchar* drawInfoBytes =
                    reinterpret_cast<device const uchar*>(&drawInfos[tid]);
                device const uchar* drawParamsBytes =
                    reinterpret_cast<device const uchar*>(&drawParams[tid]);

                // Geometry-emulation mesh shaders read the IR runtime draw
                // metadata from object and mesh stages, matching the direct
                // IRRuntimeDrawIndexedPrimitivesGeometryEmulation path.
                command.set_object_buffer(vertexBufferTable, 0);
                if (params.hasObjectArgumentTable != 0)
                    command.set_object_buffer(objectArgumentTable, kIRArgumentBufferBindPoint);
                if (params.hasMeshArgumentTable != 0)
                    command.set_mesh_buffer(meshArgumentTable, kIRArgumentBufferBindPoint);
                if (params.hasFragmentArgumentTable != 0)
                    command.set_fragment_buffer(fragmentArgumentTable, kIRArgumentBufferBindPoint);
                command.set_object_buffer(drawInfoBytes, kIRArgumentBufferUniformsBindPoint);
                command.set_mesh_buffer(drawInfoBytes, kIRArgumentBufferUniformsBindPoint);
                command.set_object_buffer(drawParamsBytes, kIRArgumentBufferDrawArgumentsBindPoint);
                command.set_mesh_buffer(drawParamsBytes, kIRArgumentBufferDrawArgumentsBindPoint);
                command.draw_mesh_threadgroups(threadgroups,
                    uint3(info.objectThreadgroupVertexStride + primitive_vertex_overlap(params.primitiveType), 1, 1),
                    uint3(params.gsMaxInputPrimitivesPerMeshThreadgroup, 1, 1));
            }
        )";

        NSError* error = nil;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        if (@available(macOS 14.0, *))
            options.languageVersion = MTLLanguageVersion3_1;

        id<MTLLibrary> library = [context.device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                               options:options
                                                                 error:&error];
        if (!library)
        {
            std::string message = "[metal3] failed to compile geometry counted indexed-indirect ICB helper";
            if (error)
                message += std::string(": ") + [[error localizedDescription] UTF8String];
            context.error(message);
            return state;
        }

        id<MTLFunction> function = [library newFunctionWithName:@"nvrhi_metal3_fill_geometry_indexed_indirect_count_icb"];
        if (!function)
        {
            context.error("[metal3] geometry counted indexed-indirect ICB helper function missing");
            return state;
        }

        // The ICB is passed to the compute shader through an argument buffer;
        // cache the encoder so each draw call only has to encode the ICB object.
        state.icbEncoder = [function newArgumentEncoderWithBufferIndex:3];
        if (!state.icbEncoder)
        {
            context.error("[metal3] failed to create geometry counted indexed-indirect ICB argument encoder");
            return state;
        }

        if (@available(macOS 11.0, *))
        {
            MTLComputePipelineDescriptor* descriptor = [[MTLComputePipelineDescriptor alloc] init];
            descriptor.computeFunction = function;
            // Required because this compute pipeline writes render mesh commands
            // into the ICB instead of only producing ordinary buffer data.
            descriptor.supportIndirectCommandBuffers = YES;
            state.pipeline = [context.device newComputePipelineStateWithDescriptor:descriptor
                                                                           options:MTLPipelineOptionNone
                                                                        reflection:nil
                                                                             error:&error];
        }
        else
        {
            state.pipeline = [context.device newComputePipelineStateWithFunction:function error:&error];
        }

        if (!state.pipeline)
        {
            std::string message = "[metal3] failed to create geometry counted indexed-indirect ICB helper pipeline";
            if (error)
                message += std::string(": ") + [[error localizedDescription] UTF8String];
            context.error(message);
        }

        return state;
    }

    /*
    // helper used by drawIndexedIndirectCount. Metal cannot
    // execute a counted indexed-indirect draw directly, so a compute shader
    // converts the NVRHI args/count buffers into an MTLIndirectCommandBuffer.
    // The pipeline runs that compute shader; icbEncoder encodes the ICB object
    // into the helper shader's argument buffer.
    */
    struct IndexedIndirectIcbFillState
    {
        id<MTLComputePipelineState> pipeline = nil;
        id<MTLArgumentEncoder> icbEncoder = nil;
    };

    // Compile and cache the ICB-fill compute pipeline once. The returned state
    // stays empty if compilation fails, and callers simply skip counted indirect
    // draws rather than trying to fall back to a CPU readback of the count.
    static const IndexedIndirectIcbFillState& getIndexedIndirectIcbFillState(const MTL3Context& context)
    {
        static std::mutex mutex;
        static IndexedIndirectIcbFillState state;
        static bool attempted = false;

        std::lock_guard<std::mutex> lock(mutex);
        if (attempted)
            return state;
        attempted = true;

        static constexpr const char* source = R"(
            #include <metal_stdlib>
            using namespace metal;

            struct DrawIndexedIndirectArguments
            {
                uint indexCount;
                uint instanceCount;
                uint startIndexLocation;
                int baseVertexLocation;
                uint startInstanceLocation;
            };

            struct IcbIndexedIndirectParams
            {
                uint maxDrawCount;
                uint paramOffsetBytes;
                uint countOffsetBytes;
                uint indexType;
                uint indexBufferOffset;
                uint primitiveType;
                uint drawArgumentsBindPoint;
                uint icbBaseIndex;
            };

            struct IcbArgumentBuffer
            {
                command_buffer icb [[id(0)]];
            };

            static primitive_type to_primitive_type(uint value)
            {
                switch (value)
                {
                case 0: return primitive_type::point;
                case 1: return primitive_type::line;
                case 2: return primitive_type::line_strip;
                case 4: return primitive_type::triangle_strip;
                default: return primitive_type::triangle;
                }
            }

            // buffers encoded into compute encoder at 0...5 pos
            // indirectParams -> indirect paramaters buffer (DrawArguments struct in nvrhi.h)
            // rawCount -> indirect draw Count
            // executionRange -> execute ICB commands from index 'n' for count 'm'
            // indexBuffer - same index buffer, that is cached from setGraphicsState fn for the drawIndexedIndirectCount cmd 
            // icbArgumentBuffer -> the MTLIndirectCommandBuffer is passed to the compute shader, to write a draw_indexed_primitives
            // --- into render_command. this is processed in the end, with :
            // --- [renderEncoder executeCommandsInBuffer:icb indirectBuffer:executionRange indirectBufferOffset:0];
            // --- this, as the name implies, executes the commands in the ICB.

            // all in all this, compute shader basically writes the drawIndexed commands into an indirect command buffer,
            // (as UAV in d3d12 terms), and then the render encoder, executes the buffer commands
            kernel void nvrhi_metal3_fill_indexed_indirect_icb(
                device const uchar* indirectParams [[buffer(0)]],
                device const uchar* rawCount [[buffer(1)]],
                device uint2* executionRange [[buffer(2)]],
                constant IcbArgumentBuffer& icbArgumentBuffer [[buffer(3)]],
                device const uchar* indexBuffer [[buffer(4)]],
                constant IcbIndexedIndirectParams& params [[buffer(5)]],
                    uint tid [[thread_position_in_grid]])
            {
                device const uint* countPtr = reinterpret_cast<device const uint*>(rawCount + params.countOffsetBytes);
                const uint gpuCount = min(*countPtr, params.maxDrawCount);

                // Metal executes an ICB over an explicit range. write that range from
                // the GPU count buffer so the render pass never needs a CPU readback.
                if (tid == 0)
                    executionRange[0] = uint2(params.icbBaseIndex, gpuCount);

                if (tid >= gpuCount)
                    return;

                render_command command(icbArgumentBuffer.icb, params.icbBaseIndex + tid);

                device const DrawIndexedIndirectArguments* args =
                    reinterpret_cast<device const DrawIndexedIndirectArguments*>(indirectParams + params.paramOffsetBytes);
                const DrawIndexedIndirectArguments a = args[tid];

                if (a.indexCount == 0 || a.instanceCount == 0)
                {
                    command.reset();
                    return;
                }

                // Metal Shader Converter reads D3D draw parameters from this runtime
                // bind point. Point every ICB command at its own source indirect args.
                device const uchar* drawArgs =
                    indirectParams + params.paramOffsetBytes + tid * uint(sizeof(DrawIndexedIndirectArguments));
                command.set_vertex_buffer(drawArgs, params.drawArgumentsBindPoint);

                if (params.indexType == 0)
                {
                    device const ushort* indices =
                        reinterpret_cast<device const ushort*>(indexBuffer + params.indexBufferOffset) + a.startIndexLocation;
                    command.draw_indexed_primitives(to_primitive_type(params.primitiveType),
                        a.indexCount,
                        indices,
                        a.instanceCount,
                        uint(a.baseVertexLocation),
                        a.startInstanceLocation);
                }
                else
                {
                    device const uint* indices =
                        reinterpret_cast<device const uint*>(indexBuffer + params.indexBufferOffset) + a.startIndexLocation;
                    command.draw_indexed_primitives(to_primitive_type(params.primitiveType),
                        a.indexCount,
                        indices,
                        a.instanceCount,
                        uint(a.baseVertexLocation),
                        a.startInstanceLocation);
                }
            }
        )";

        NSError* error = nil;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        if (@available(macOS 13.0, *))
            options.languageVersion = MTLLanguageVersion3_0;

        id<MTLLibrary> library = [context.device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                               options:options
                                                                 error:&error];
        if (!library)
        {
            std::string message = "[metal3] failed to compile indexed-indirect ICB helper";
            if (error)
                message += std::string(": ") + [[error localizedDescription] UTF8String];
            context.error(message);
            return state;
        }

        id<MTLFunction> function = [library newFunctionWithName:@"nvrhi_metal3_fill_indexed_indirect_icb"];
        if (!function)
        {
            context.error("[metal3] indexed-indirect ICB helper function missing");
            return state;
        }

        state.icbEncoder = [function newArgumentEncoderWithBufferIndex:3];
        if (!state.icbEncoder)
        {
            context.error("[metal3] failed to create indexed-indirect ICB argument encoder");
            return state;
        }

        if (@available(macOS 11.0, *))
        {
            MTLComputePipelineDescriptor* descriptor = [[MTLComputePipelineDescriptor alloc] init];
            descriptor.computeFunction = function;
            // Required because this compute pipeline writes render commands into
            // an MTLIndirectCommandBuffer.
            descriptor.supportIndirectCommandBuffers = YES;
            state.pipeline = [context.device newComputePipelineStateWithDescriptor:descriptor
                                                                           options:MTLPipelineOptionNone
                                                                        reflection:nil
                                                                             error:&error];
        }
        else
        {
            state.pipeline = [context.device newComputePipelineStateWithFunction:function error:&error];
        }

        if (!state.pipeline)
        {
            std::string message = "[metal3] failed to create indexed-indirect ICB helper pipeline";
            if (error)
                message += std::string(": ") + [[error localizedDescription] UTF8String];
            context.error(message); 
        }
        
        return state;
    }

    static bool traceMetalRuntime()
    {
        static bool enabled = [] {
            const char* value = std::getenv("LDV_METAL3_TRACE");
#if defined(NDEBUG)
            return value && std::string(value) != "0";
#else
            return !value || std::string(value) != "0";
#endif
        }();
        return enabled;
    }

    static bool argumentTableStatsEnabled()
    {
        static bool enabled = [] {
            const char* value = std::getenv("LDV_METAL3_ARGUMENT_TABLE_STATS");
            return value && std::string(value) != "0";
        }();
        return enabled;
    }

    static bool indirectResourceStatsEnabled()
    {
        static bool enabled = [] {
            const char* value = std::getenv("LDV_METAL3_INDIRECT_RESOURCE_STATS");
            return value && std::string(value) != "0";
        }();
        return enabled;
    }

    static size_t alignUp(size_t value, size_t alignment)
    {
        if (alignment <= 1)
            return value;
        return (value + alignment - 1) & ~(alignment - 1);
    }

    static const char* resourceTypeName(ResourceType type)
    {
        switch (type)
        {
        case ResourceType::Texture_SRV: return "Texture_SRV";
        case ResourceType::Texture_UAV: return "Texture_UAV";
        case ResourceType::TypedBuffer_SRV: return "TypedBuffer_SRV";
        case ResourceType::TypedBuffer_UAV: return "TypedBuffer_UAV";
        case ResourceType::StructuredBuffer_SRV: return "StructuredBuffer_SRV";
        case ResourceType::StructuredBuffer_UAV: return "StructuredBuffer_UAV";
        case ResourceType::RawBuffer_SRV: return "RawBuffer_SRV";
        case ResourceType::RawBuffer_UAV: return "RawBuffer_UAV";
        case ResourceType::ConstantBuffer: return "ConstantBuffer";
        case ResourceType::VolatileConstantBuffer: return "VolatileConstantBuffer";
        case ResourceType::Sampler: return "Sampler";
        case ResourceType::None: return "None";
        default: return "Other";
        }
    }

    static MetalArgumentTableCacheKey makeArgumentTableCacheKey(const MetalStageBindingPlan& plan, const BindingSetVector& bindingSets)
    {
        MetalArgumentTableCacheKey key;
        key.planId = plan.uniqueId;
        const uint32_t count = std::min<uint32_t>(uint32_t(bindingSets.size()), c_MaxBindingLayouts);
        key.bindingSetCount = count;
        for (uint32_t i = 0; i < count; ++i)
        {
            auto* set = static_cast<BindingSet*>(bindingSets[i]);
            key.bindingSetIds[i] = set ? set->uniqueId : 0;
        }
        return key;
    }

    static bool bindingSetsHaveDynamicNativeResources(const MetalStageBindingPlan& plan, const BindingSetVector& bindingSets)
    {
        for (uint32_t i = 0; i < bindingSets.size() && i < c_MaxBindingLayouts; ++i)
        {
            if ((plan.usedLayoutMask & (1u << i)) == 0)
                continue;
            auto* set = static_cast<BindingSet*>(bindingSets[i]);
            if (set && set->hasDynamicNativeResource)
                return true;
        }
        return false;
    }

    static IRRuntimePrimitiveType convertRuntimePrimitiveType(PrimitiveType primitiveType)
    {
        switch (primitiveType)
        {
        case PrimitiveType::PointList: return IRRuntimePrimitiveTypePoint;
        case PrimitiveType::LineList: return IRRuntimePrimitiveTypeLine;
        case PrimitiveType::LineStrip: return IRRuntimePrimitiveTypeLineStrip;
        case PrimitiveType::TriangleStrip: return IRRuntimePrimitiveTypeTriangleStrip;
        case PrimitiveType::TriangleListWithAdjacency: return IRRuntimePrimitiveTypeTriangleWithAdj;
        case PrimitiveType::TriangleStripWithAdjacency: return IRRuntimePrimitiveTypeTriangleWithAdj;
        case PrimitiveType::TriangleList:
        case PrimitiveType::TriangleFan:
        default:
            return IRRuntimePrimitiveTypeTriangle;
        }
    }

    // Metal binding model:
    // - regular CB/SRV/UAV/sampler bindings are encoded into Metal Shader
    //   Converter descriptor tables using the reflected per-stage plan.
    // - volatile constant buffers are also encoded as descriptor-table CBVs,
    //   but their IRBufferView points at the current command-list upload
    //   allocation produced by writeBuffer().
    // - vertex, index, indirect, helper, and argument-table buffers remain
    //   direct Metal bindings because they are not ordinary shader resources.
    static const MetalBindingResource* findArgumentTableResource(
        const BindingSetVector& bindingSets,
        const MetalBindingPlanEntry& planEntry)
    {
        if (!planEntry.layoutMatched || planEntry.layoutIndex >= bindingSets.size())
            return nullptr;

        auto* set = static_cast<BindingSet*>(bindingSets[planEntry.layoutIndex]);
        if (!set)
            return nullptr;

        return set->findEntry(planEntry.argumentType, planEntry.slot);
    }

    bool CommandList::encodeArgumentTableEntry(IRDescriptorTableEntry* entry, const MetalBindingResource& resource)
    {
        if (resource.hasPreEncodedEntry)
        {
            std::memcpy(entry, &resource.preEncodedEntry, sizeof(IRDescriptorTableEntry));
            return true;
        }

        switch (resource.type)
        {
        case ResourceType::Texture_SRV:
        case ResourceType::Texture_UAV:
        {
            auto* tex = static_cast<Texture*>(resource.resource.Get());
            id<MTLTexture> nativeTex = (tex && !tex->ownsTexture) ? tex->texture : resource.texture;
            if (!nativeTex)
                return false;
            IRDescriptorTableSetTexture(entry, nativeTex, 0.f, 0);
            return true;
        }
        case ResourceType::Sampler:
            if (!resource.sampler)
                return false;
            IRDescriptorTableSetSampler(entry, resource.sampler, resource.samplerMipBias);
            return true;
        case ResourceType::VolatileConstantBuffer:
        {
            auto* buffer = static_cast<Buffer*>(resource.resource.Get());
            auto allocationIt = buffer ? m_VolatileBufferAllocations.find(buffer) : m_VolatileBufferAllocations.end();
            if (!buffer || allocationIt == m_VolatileBufferAllocations.end() || !allocationIt->second.allocation.buffer)
                return false;

            const VolatileBufferAllocation& volatileAllocation = allocationIt->second;
            if (resource.bufferOffset >= volatileAllocation.writtenSize)
                return false;

            IRBufferView view{};
            view.buffer = volatileAllocation.allocation.buffer;
            view.bufferOffset = volatileAllocation.allocation.offset + resource.bufferOffset;
            view.bufferSize = NSUInteger(volatileAllocation.writtenSize - resource.bufferOffset);
            view.textureBufferView = nil;
            view.textureViewOffsetInElements = 0;
            view.typedBuffer = false;
            IRDescriptorTableSetBufferView(entry, &view);
            return true;
        }
        case ResourceType::ConstantBuffer:
        case ResourceType::TypedBuffer_SRV:
        case ResourceType::TypedBuffer_UAV:
        case ResourceType::StructuredBuffer_SRV:
        case ResourceType::StructuredBuffer_UAV:
        case ResourceType::RawBuffer_SRV:
        case ResourceType::RawBuffer_UAV:
        {
            if (!resource.buffer)
                return false;

            IRBufferView view{};
            view.buffer = resource.buffer;
            view.bufferOffset = resource.bufferOffset;
            view.bufferSize = resource.bufferSize;
            view.textureBufferView = nil;
            view.textureViewOffsetInElements = 0;
            view.typedBuffer = false;
            IRDescriptorTableSetBufferView(entry, &view);
            return true;
        }
        default:
            return false;
        }
    }

    // Batched, deduplicated resource usage per BindingSet per encoder.
    // When MTLResidencySet is active on the queue, immutable read-only textures
    // (such as the 1024-slot bindless gTextures array) are already resident and
    // require no per-encoder useResource: calls unless written by a blit in this
    // same command buffer.
    void CommandList::useArgumentTableResources(id<MTLComputeCommandEncoder> encoder, const BindingSetVector& bindingSets, const MetalStageBindingPlan& plan)
    {
        const bool residencyActive = m_Context.residencyManager && m_Context.residencyManager->isEnabled();
        if (residencyActive && !m_BlitWrittenTextures.empty() && !m_ComputeEncoderBlitTexturesSynced)
        {
            [encoder useResources:m_BlitWrittenTextures.data()
                            count:m_BlitWrittenTextures.size()
                            usage:MTLResourceUsageRead];
            m_ComputeEncoderBlitTexturesSynced = true;
        }

        const uint32_t count = std::min<uint32_t>(uint32_t(bindingSets.size()), c_MaxBindingLayouts);
        for (uint32_t layoutIndex = 0; layoutIndex < count; ++layoutIndex)
        {
            const uint8_t bit = uint8_t(1u << layoutIndex);
            if ((plan.usedLayoutMask & bit) == 0)
                continue;

            auto* set = static_cast<BindingSet*>(bindingSets[layoutIndex]);
            if (!set)
                continue;

            ComputeEncoderUsedBindingSet* tracked = nullptr;
            for (ComputeEncoderUsedBindingSet& entry : m_ComputeEncoderUsedBindingSets)
            {
                if (entry.set == set)
                {
                    tracked = &entry;
                    break;
                }
            }
            if (!tracked)
            {
                m_ComputeEncoderUsedBindingSets.push_back(ComputeEncoderUsedBindingSet{ set, false, false });
                tracked = &m_ComputeEncoderUsedBindingSets.back();
            }

            if ((plan.srvCbvLayoutMask & bit) != 0 && !tracked->readUsed)
            {
                const auto& readList = residencyActive ? set->uniqueHazardTrackedReadResources : set->uniqueReadResources;
                if (!readList.empty())
                {
                    [encoder useResources:readList.data()
                                    count:readList.size()
                                    usage:MTLResourceUsageRead];
                }
                tracked->readUsed = true;
            }

            if ((plan.uavLayoutMask & bit) != 0 && !tracked->readWriteUsed)
            {
                if (!set->uniqueReadWriteResources.empty())
                {
                    [encoder useResources:set->uniqueReadWriteResources.data()
                                    count:set->uniqueReadWriteResources.size()
                                    usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                }
                tracked->readWriteUsed = true;
            }

            if (set->hasVolatileBuffers)
            {
                for (uint32_t entryIdx : set->volatileBufferEntryIndices)
                {
                    const MetalBindingResource& res = set->entries[entryIdx];
                    auto* buffer = static_cast<Buffer*>(res.resource.Get());
                    auto it = buffer ? m_VolatileBufferAllocations.find(buffer) : m_VolatileBufferAllocations.end();
                    if (it != m_VolatileBufferAllocations.end() && it->second.allocation.buffer)
                        [encoder useResource:it->second.allocation.buffer usage:MTLResourceUsageRead];
                }
            }
        }
    }

    void CommandList::useArgumentTableResources(id<MTLRenderCommandEncoder> encoder, const BindingSetVector& bindingSets, const MetalStageBindingPlan& plan, MTLRenderStages stages)
    {
        const bool residencyActive = m_Context.residencyManager && m_Context.residencyManager->isEnabled();
        if (residencyActive && !m_BlitWrittenTextures.empty())
        {
            const MTLRenderStages missingBlitStages = stages & ~m_RenderEncoderBlitTexturesSyncedStages;
            if (missingBlitStages != 0)
            {
                [encoder useResources:m_BlitWrittenTextures.data()
                                count:m_BlitWrittenTextures.size()
                                usage:MTLResourceUsageRead
                               stages:missingBlitStages];
                m_RenderEncoderBlitTexturesSyncedStages |= missingBlitStages;
            }
        }

        const uint32_t count = std::min<uint32_t>(uint32_t(bindingSets.size()), c_MaxBindingLayouts);
        for (uint32_t layoutIndex = 0; layoutIndex < count; ++layoutIndex)
        {
            const uint8_t bit = uint8_t(1u << layoutIndex);
            if ((plan.usedLayoutMask & bit) == 0)
                continue;

            auto* set = static_cast<BindingSet*>(bindingSets[layoutIndex]);
            if (!set)
                continue;

            EncoderUsedBindingSet* tracked = nullptr;
            for (EncoderUsedBindingSet& entry : m_RenderEncoderUsedBindingSets)
            {
                if (entry.set == set)
                {
                    tracked = &entry;
                    break;
                }
            }
            if (!tracked)
            {
                m_RenderEncoderUsedBindingSets.push_back(EncoderUsedBindingSet{ set, 0, 0 });
                tracked = &m_RenderEncoderUsedBindingSets.back();
            }

            if ((plan.srvCbvLayoutMask & bit) != 0)
            {
                const MTLRenderStages missingRead = stages & ~tracked->readStages;
                if (missingRead != 0)
                {
                    const auto& readList = residencyActive ? set->uniqueHazardTrackedReadResources : set->uniqueReadResources;
                    if (!readList.empty())
                    {
                        [encoder useResources:readList.data()
                                        count:readList.size()
                                        usage:MTLResourceUsageRead
                                       stages:missingRead];
                    }
                    tracked->readStages |= missingRead;
                }
            }

            if ((plan.uavLayoutMask & bit) != 0)
            {
                const MTLRenderStages missingRW = stages & ~tracked->readWriteStages;
                if (missingRW != 0)
                {
                    if (!set->uniqueReadWriteResources.empty())
                    {
                        [encoder useResources:set->uniqueReadWriteResources.data()
                                        count:set->uniqueReadWriteResources.size()
                                        usage:MTLResourceUsageRead | MTLResourceUsageWrite
                                       stages:missingRW];
                    }
                    tracked->readWriteStages |= missingRW;
                }
            }

            if (set->hasVolatileBuffers)
            {
                for (uint32_t entryIdx : set->volatileBufferEntryIndices)
                {
                    const MetalBindingResource& res = set->entries[entryIdx];
                    auto* buffer = static_cast<Buffer*>(res.resource.Get());
                    auto it = buffer ? m_VolatileBufferAllocations.find(buffer) : m_VolatileBufferAllocations.end();
                    if (it != m_VolatileBufferAllocations.end() && it->second.allocation.buffer)
                        [encoder useResource:it->second.allocation.buffer usage:MTLResourceUsageRead stages:stages];
                }
            }
        }
    }

    // Upload buffers retain their historical 4 MiB minimum by default. Callers
    // may request a smaller dedicated page size for a different data class.
    // Completed chunks above the warm cap (and any oversized burst chunks) are
    // reclaimed immediately when Metal's completion handler fires so level-load
    // upload bursts don't stay resident forever.
    UploadManager::UploadManager(const MTL3Context& context, size_t uploadChunkSize, size_t scratchMaxMem,
        bool isScratchBuffer, size_t minimumChunkSize, size_t initialChunkCount)
        : m_Context(context)
        , m_State(std::make_shared<State>())
    {
        (void)scratchMaxMem;
        (void)isScratchBuffer;

        m_State->residencyManager = context.residencyManager;
        m_State->defaultChunkSize = std::max(uploadChunkSize, minimumChunkSize);
        m_State->maxWarmChunks = std::max<size_t>(3, initialChunkCount);

        m_State->chunks.reserve(initialChunkCount);
        for (size_t index = 0; index < initialChunkCount; ++index)
        {
            id<MTLBuffer> buffer = [m_Context.device newBufferWithLength:NSUInteger(m_State->defaultChunkSize)
                                                                  options:MTLResourceStorageModeShared];
            if (!buffer)
            {
                m_Context.error("[nvrhi] Failed to allocate initial Metal upload chunk.");
                break;
            }

            Chunk chunk;
            chunk.buffer = buffer;
            chunk.cpuAddress = static_cast<uint8_t*>([buffer contents]);
            chunk.size = m_State->defaultChunkSize;
            m_State->chunks.push_back(chunk);
            if (m_State->residencyManager)
                m_State->residencyManager->addAllocation(buffer);
        }
    }

    UploadManager::~UploadManager()
    {
        std::lock_guard<std::mutex> lock(m_State->mutex);
        if (m_State->residencyManager)
        {
            for (const Chunk& chunk : m_State->chunks)
            {
                if (chunk.buffer)
                    m_State->residencyManager->removeAllocation(chunk.buffer);
            }
        }
        m_State->chunks.clear();
        m_State->currentChunk = size_t(-1);
    }

    size_t UploadManager::getChunkCount() const
    {
        std::lock_guard<std::mutex> lock(m_State->mutex);
        return m_State->chunks.size();
    }

    void UploadManager::trimCompletedChunksLocked(State& state)
    {
        size_t warmKept = 0;
        size_t index = 0;
        while (index < state.chunks.size())
        {
            const Chunk& chunk = state.chunks[index];
            const bool isCurrent = (index == state.currentChunk);
            if (!isCurrent && chunk.lastUsedSerial <= state.completedSerial)
            {
                const bool isOversized = chunk.size > state.defaultChunkSize;
                if (!isOversized && warmKept < state.maxWarmChunks)
                {
                    ++warmKept;
                    ++index;
                    continue;
                }

                if (state.residencyManager && chunk.buffer)
                    state.residencyManager->removeAllocation(chunk.buffer);
                state.chunks.erase(state.chunks.begin() + ptrdiff_t(index));
                if (state.currentChunk != size_t(-1) && index < state.currentChunk)
                    --state.currentChunk;
                continue;
            }
            ++index;
        }
    }

    // called from cmdList.open; every upload allocation made while open is tagged with m_ActiveSerial
    void UploadManager::beginCommandBuffer()
    {
        std::lock_guard<std::mutex> lock(m_State->mutex);
        m_ActiveSerial = ++m_SubmittedSerial;
        m_State->currentChunk = size_t(-1);
        trimCompletedChunksLocked(*m_State);
    }

    /*
     * called from CommandList::close() before commit.
     * Attaches a Metal completion handler that advances completedSerial and
     * immediately trims excess/oversized completed chunks.
     */
    void UploadManager::submitCommandBuffer(id<MTLCommandBuffer> commandBuffer)
    {
        if (!commandBuffer || m_ActiveSerial == 0)
            return;

        {
            std::lock_guard<std::mutex> lock(m_State->mutex);
            m_State->currentChunk = size_t(-1);
        }
        const uint64_t submittedSerial = m_ActiveSerial;
        std::shared_ptr<State> state = m_State;
        [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer>) {
            std::lock_guard<std::mutex> lock(state->mutex);
            if (state->completedSerial < submittedSerial)
                state->completedSerial = submittedSerial;
            trimCompletedChunksLocked(*state);
        }];
    }

    /*
     * finds a chunk with enough free space, or creates a new one.
     */
    UploadManager::Chunk* UploadManager::findOrCreateChunkLocked(size_t size, size_t alignment)
    {
        if (m_State->currentChunk != size_t(-1))
        {
            Chunk& chunk = m_State->chunks[m_State->currentChunk];
            if (alignUp(chunk.offset, alignment) + size <= chunk.size)
                return &chunk;
        }

        const uint64_t completedSerial = m_State->completedSerial;
        for (size_t index = 0; index < m_State->chunks.size(); ++index)
        {
            Chunk& chunk = m_State->chunks[index];
            if (chunk.lastUsedSerial <= completedSerial && size <= chunk.size)
            {
                chunk.offset = 0;
                m_State->currentChunk = index;
                return &chunk;
            }
        }

        const size_t chunkSize = std::max(m_State->defaultChunkSize, alignUp(size, alignment));
        id<MTLBuffer> buffer = [m_Context.device newBufferWithLength:NSUInteger(chunkSize) options:MTLResourceStorageModeShared];
        if (!buffer)
        {
            m_Context.error("[nvrhi] Failed to allocate Metal upload chunk.");
            return nullptr;
        }

        Chunk chunk;
        chunk.buffer = buffer;
        chunk.cpuAddress = static_cast<uint8_t*>([buffer contents]);
        chunk.size = chunkSize;
        m_State->chunks.push_back(chunk);
        if (m_State->residencyManager)
            m_State->residencyManager->addAllocation(buffer);
        m_State->currentChunk = m_State->chunks.size() - 1;
        return &m_State->chunks.back();
    }

    // public allocator, used for asking chunks
    UploadAllocation UploadManager::suballocate(size_t size, size_t alignment)
    {
        UploadAllocation allocation;
        if (size == 0)
            return allocation;

        if (m_ActiveSerial == 0)
            beginCommandBuffer();

        std::lock_guard<std::mutex> lock(m_State->mutex);
        Chunk* chunk = findOrCreateChunkLocked(size, alignment);
        if (!chunk)
            return allocation;

        const size_t offset = alignUp(chunk->offset, alignment);
        allocation.buffer = chunk->buffer;
        allocation.offset = NSUInteger(offset);
        allocation.cpuAddress = chunk->cpuAddress + offset;

        chunk->offset = offset + size;
        chunk->lastUsedSerial = m_ActiveSerial;
        return allocation;
    }

    PersistentArgumentTableCache::PersistentArgumentTableCache(const MTL3Context& context)
        : m_Context(context)
        , m_CompletedSerial(std::make_shared<std::atomic<uint64_t>>(0))
    {
        m_Cache.reserve(128);
    }

    PersistentArgumentTableCache::~PersistentArgumentTableCache()
    {
        if (m_Context.residencyManager)
        {
            for (const Page& page : m_Pages)
                if (page.buffer) m_Context.residencyManager->removeAllocation(page.buffer);
            for (const RetiredPage& page : m_RetiredPages)
                if (page.buffer) m_Context.residencyManager->removeAllocation(page.buffer);
        }
    }

    void PersistentArgumentTableCache::beginCommandBuffer()
    {
        m_ActiveSerial = ++m_SubmittedSerial;
        reclaimRetiredPages();
    }

    void PersistentArgumentTableCache::submitCommandBuffer(id<MTLCommandBuffer> commandBuffer)
    {
        if (!commandBuffer || m_ActiveSerial == 0)
            return;

        const uint64_t submittedSerial = m_ActiveSerial;
        std::shared_ptr<std::atomic<uint64_t>> completedSerial = m_CompletedSerial;
        [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer>) {
            uint64_t previousValue = completedSerial->load(std::memory_order_relaxed);
            while (previousValue < submittedSerial &&
                !completedSerial->compare_exchange_weak(previousValue, submittedSerial,
                    std::memory_order_release, std::memory_order_relaxed))
            {
            }
        }];
    }

    void PersistentArgumentTableCache::reclaimRetiredPages()
    {
        if (m_RetiredPages.empty())
            return;
        const uint64_t completed = m_CompletedSerial->load(std::memory_order_acquire);
        auto it = m_RetiredPages.begin();
        while (it != m_RetiredPages.end())
        {
            if (it->retireSerial <= completed)
            {
                if (m_Context.residencyManager && it->buffer)
                    m_Context.residencyManager->removeAllocation(it->buffer);
                it = m_RetiredPages.erase(it);
            }
            else
            {
                ++it;
            }
        }
    }

    void PersistentArgumentTableCache::resetCache()
    {
        for (Page& page : m_Pages)
        {
            if (page.buffer)
                m_RetiredPages.push_back(RetiredPage{ page.buffer, m_ActiveSerial });
        }
        m_Pages.clear();
        m_TotalBytes = 0;
        m_Cache.clear();
    }

    bool PersistentArgumentTableCache::find(const MetalArgumentTableCacheKey& key, ArgumentTableAllocation& outAllocation) const
    {
        auto it = m_Cache.find(key);
        if (it == m_Cache.end())
            return false;
        outAllocation = it->second;
        return true;
    }

    ArgumentTableAllocation PersistentArgumentTableCache::allocate(size_t size, size_t alignment)
    {
        ArgumentTableAllocation allocation;
        if (size == 0)
            return allocation;

        if (m_Cache.size() >= kMaxCachedTables || m_TotalBytes >= kMaxTotalBytes)
            resetCache();

        for (Page& page : m_Pages)
        {
            const size_t offset = alignUp(page.offset, alignment);
            if (offset + size <= page.capacity)
            {
                allocation.buffer = page.buffer;
                allocation.offset = NSUInteger(offset);
                allocation.cpuAddress = page.cpuAddress + offset;
                page.offset = offset + size;
                return allocation;
            }
        }

        const size_t pageSize = std::max(kPageSize, alignUp(size, alignment));
        id<MTLBuffer> buffer = [m_Context.device newBufferWithLength:NSUInteger(pageSize)
                                                             options:MTLResourceStorageModeShared];
        if (!buffer)
        {
            m_Context.error("[nvrhi] Failed to allocate persistent Metal argument table page.");
            return allocation;
        }
        if (m_Context.residencyManager)
            m_Context.residencyManager->addAllocation(buffer);

        Page page;
        page.buffer = buffer;
        page.cpuAddress = static_cast<uint8_t*>([buffer contents]);
        page.capacity = pageSize;
        page.offset = size;
        m_Pages.push_back(page);
        m_TotalBytes += pageSize;

        allocation.buffer = buffer;
        allocation.offset = 0;
        allocation.cpuAddress = page.cpuAddress;
        return allocation;
    }

    void PersistentArgumentTableCache::insert(const MetalArgumentTableCacheKey& key, const ArgumentTableAllocation& allocation)
    {
        m_Cache.emplace(key, allocation);
    }

    bool TransientIndirectResourcePool::IndirectCommandBufferKey::operator==(const IndirectCommandBufferKey& other) const
    {
        return commandTypes == other.commandTypes &&
            inheritPipelineState == other.inheritPipelineState &&
            inheritBuffers == other.inheritBuffers &&
            maxVertexBufferBindCount == other.maxVertexBufferBindCount &&
            maxFragmentBufferBindCount == other.maxFragmentBufferBindCount &&
            maxObjectBufferBindCount == other.maxObjectBufferBindCount &&
            maxMeshBufferBindCount == other.maxMeshBufferBindCount;
    }

    TransientIndirectResourcePool::TransientIndirectResourcePool(const MTL3Context& context)
        : m_Context(context)
        , m_State(std::make_shared<State>())
    {
        // The renderer permits three frames in flight. Pages are created lazily
        // in these slots only when an indirect path actually needs them.
        // no one in their sane mind goes beyond 3; less than 3 is fine here
        m_State->residencyManager = context.residencyManager;
        m_State->slots.resize(3);
    }

    TransientIndirectResourcePool::~TransientIndirectResourcePool()
    {
        std::lock_guard<std::mutex> lock(m_State->mutex);
        if (m_State->residencyManager)
        {
            for (const FrameSlot& slot : m_State->slots)
            {
                for (const BufferPage& p : slot.sharedPages)
                    if (p.buffer) m_State->residencyManager->removeAllocation(p.buffer);
                for (const BufferPage& p : slot.privatePages)
                    if (p.buffer) m_State->residencyManager->removeAllocation(p.buffer);
                for (const PooledIndirectCommandBuffer& icb : slot.indirectCommandBuffers)
                    if (icb.commandBuffer) m_State->residencyManager->removeAllocation(icb.commandBuffer);
            }
        }
        m_State->slots.clear();
    }

    void TransientIndirectResourcePool::beginCommandBuffer()
    {
        std::lock_guard<std::mutex> lock(m_State->mutex);
        m_ActiveSlot = size_t(-1);
        for (size_t index = 0; index < m_State->slots.size(); ++index)
        {
            if (!m_State->slots[index].inFlight)
            {
                m_ActiveSlot = index;
                break;
            }
        }

        if (m_ActiveSlot == size_t(-1))
        {
            // Never overwrite resources that an earlier command buffer may
            // still use. An overflow slot is returned to the same free pool
            // once its completion handler fires.
            m_State->slots.emplace_back();
            m_ActiveSlot = m_State->slots.size() - 1;
            m_State->slots[m_ActiveSlot].isOverflow = true;
        }

        FrameSlot& slot = m_State->slots[m_ActiveSlot];
        slot.inFlight = true;
        slot.stats = {};
        slot.stats.usedOverflowSlot = slot.isOverflow;

        constexpr NSUInteger kDefaultPageSize = 1024 * 1024;
        constexpr uint32_t kMaxIdleFrames = 4;
        constexpr uint32_t kMaxOversizedIdleFrames = 2;

        auto trimPages = [&](std::vector<BufferPage>& pages) {
            auto it = pages.begin();
            while (it != pages.end())
            {
                ++it->idleFrames;
                const uint32_t limit = it->capacity > kDefaultPageSize ? kMaxOversizedIdleFrames : kMaxIdleFrames;
                if (it->idleFrames >= limit)
                {
                    if (m_State->residencyManager && it->buffer)
                        m_State->residencyManager->removeAllocation(it->buffer);
                    it = pages.erase(it);
                }
                else
                {
                    it->writeOffset = 0;
                    ++it;
                }
            }
        };

        trimPages(slot.sharedPages);
        trimPages(slot.privatePages);

        auto icbIt = slot.indirectCommandBuffers.begin();
        while (icbIt != slot.indirectCommandBuffers.end())
        {
            ++icbIt->idleFrames;
            if (icbIt->idleFrames >= kMaxIdleFrames)
            {
                if (m_State->residencyManager && icbIt->commandBuffer)
                    m_State->residencyManager->removeAllocation(icbIt->commandBuffer);
                icbIt = slot.indirectCommandBuffers.erase(icbIt);
            }
            else
            {
                icbIt->writeOffset = 0;
                ++icbIt;
            }
        }
    }

    void TransientIndirectResourcePool::submitCommandBuffer(id<MTLCommandBuffer> commandBuffer)
    {
        if (!commandBuffer || m_ActiveSlot == size_t(-1))
            return;

        const std::shared_ptr<State> state = m_State;
        const size_t slotIndex = m_ActiveSlot;
        [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer>) {
            std::lock_guard<std::mutex> lock(state->mutex);
            if (slotIndex < state->slots.size())
            {
                FrameSlot& slot = state->slots[slotIndex];
                slot.inFlight = false;
                if (slot.isOverflow)
                {
                    if (state->residencyManager)
                    {
                        for (const BufferPage& p : slot.sharedPages)
                            if (p.buffer) state->residencyManager->removeAllocation(p.buffer);
                        for (const BufferPage& p : slot.privatePages)
                            if (p.buffer) state->residencyManager->removeAllocation(p.buffer);
                        for (const PooledIndirectCommandBuffer& icb : slot.indirectCommandBuffers)
                            if (icb.commandBuffer) state->residencyManager->removeAllocation(icb.commandBuffer);
                    }
                    slot.sharedPages.clear();
                    slot.privatePages.clear();
                    slot.indirectCommandBuffers.clear();
                }
            }
        }];
        m_ActiveSlot = size_t(-1);
    }

    TransientIndirectResourcePool::Stats TransientIndirectResourcePool::getActiveStats() const
    {
        std::lock_guard<std::mutex> lock(m_State->mutex);
        if (m_ActiveSlot == size_t(-1) || m_ActiveSlot >= m_State->slots.size())
            return {};
        Stats stats = m_State->slots[m_ActiveSlot].stats;
        stats.sharedPageCount = m_State->slots[m_ActiveSlot].sharedPages.size();
        stats.privatePageCount = m_State->slots[m_ActiveSlot].privatePages.size();
        return stats;
    }

    TransientBufferAllocation TransientIndirectResourcePool::allocate(
        NSUInteger size, NSUInteger alignment, MTLResourceOptions options,
        std::vector<BufferPage> FrameSlot::*pages)
    {
        TransientBufferAllocation allocation;
        std::lock_guard<std::mutex> lock(m_State->mutex);
        if (size == 0 || m_ActiveSlot == size_t(-1) || m_ActiveSlot >= m_State->slots.size())
            return allocation;

        FrameSlot& slot = m_State->slots[m_ActiveSlot];
        std::vector<BufferPage>& pageList = slot.*pages;
        const NSUInteger alignedSize = NSUInteger(alignUp(size, alignment));

        for (BufferPage& page : pageList)
        {
            const NSUInteger offset = NSUInteger(alignUp(page.writeOffset, alignment));
            if (offset <= page.capacity && alignedSize <= page.capacity - offset)
            {
                // This is only a slice reservation. No native Metal resource is
                // created for normal indirect calls while an existing page fits.
                allocation.buffer = page.buffer;
                allocation.offset = offset;
                allocation.size = size;
                allocation.cpuAddress = page.cpuAddress ? page.cpuAddress + offset : nullptr;
                page.writeOffset = offset + alignedSize;
                page.idleFrames = 0;
                slot.stats.bytesReserved += size;
                return allocation;
            }
        }

        // A page is created only after all existing pages in this completed
        // frame slot are full. Oversized requests receive one reusable page.
        constexpr NSUInteger kPageSize = 1024 * 1024;
        const NSUInteger pageSize = std::max(kPageSize, alignedSize);
        id<MTLBuffer> buffer = [m_Context.device newBufferWithLength:pageSize options:options];
        if (!buffer)
        {
            m_Context.error("[metal3] failed to allocate transient indirect resource page");
            return allocation;
        }

        BufferPage page;
        page.buffer = buffer;
        page.capacity = pageSize;
        page.cpuAddress = options == MTLResourceStorageModeShared
            ? static_cast<uint8_t*>([buffer contents]) : nullptr;
        page.writeOffset = alignedSize;
        page.idleFrames = 0;
        pageList.push_back(page);
        if (m_State->residencyManager)
            m_State->residencyManager->addAllocation(buffer);

        if (options == MTLResourceStorageModeShared)
            ++slot.stats.sharedPagesCreated;
        else
            ++slot.stats.privatePagesCreated;
        slot.stats.bytesReserved += size;

        allocation.buffer = buffer;
        allocation.size = size;
        allocation.cpuAddress = page.cpuAddress;
        return allocation;
    }

    // Shared pages use MTLResourceStorageModeShared and expose CPU memory. They hold data written by the CPU:
    // -> "paramsBuffer" contents
    // -> "icbArgumentBuffer" contents populated through MTLArgumentEncoder

    TransientBufferAllocation TransientIndirectResourcePool::allocateShared(NSUInteger size, NSUInteger alignment)
    {
        return allocate(size, alignment, MTLResourceStorageModeShared, &FrameSlot::sharedPages);
    }

    /*
    // Private pages use MTLResourceStorageModePrivate; CPU address is null. They hold GPU-only data:
    // executionRange
    // drawInfoBuffer
    // drawParamsBuffer
    // meshIndirectArgsBuffer
    */
    TransientBufferAllocation TransientIndirectResourcePool::allocatePrivate(NSUInteger size, NSUInteger alignment)
    {
        return allocate(size, alignment, MTLResourceStorageModePrivate, &FrameSlot::privatePages);
    }

    id<MTLIndirectCommandBuffer> TransientIndirectResourcePool::acquireIndirectCommandBufferRange(
        MTLIndirectCommandBufferDescriptor* descriptor, NSUInteger requiredCount,
        NSUInteger* outBaseIndex, bool* wasCreated, NSUInteger* capacityOut)
    {
        if (outBaseIndex)
            *outBaseIndex = 0;
        if (wasCreated)
            *wasCreated = false;
        if (capacityOut)
            *capacityOut = 0;
        std::lock_guard<std::mutex> lock(m_State->mutex);
        if (!descriptor || requiredCount == 0 || m_ActiveSlot == size_t(-1) || m_ActiveSlot >= m_State->slots.size())
            return nil;

        IndirectCommandBufferKey key;
        key.commandTypes = descriptor.commandTypes;
        key.inheritPipelineState = descriptor.inheritPipelineState;
        key.inheritBuffers = descriptor.inheritBuffers;
        key.maxVertexBufferBindCount = descriptor.maxVertexBufferBindCount;
        key.maxFragmentBufferBindCount = descriptor.maxFragmentBufferBindCount;
        key.maxObjectBufferBindCount = descriptor.maxObjectBufferBindCount;
        key.maxMeshBufferBindCount = descriptor.maxMeshBufferBindCount;

        FrameSlot& slot = m_State->slots[m_ActiveSlot];
        for (PooledIndirectCommandBuffer& pooled : slot.indirectCommandBuffers)
        {
            if (pooled.key == key && pooled.writeOffset <= pooled.capacity &&
                requiredCount <= pooled.capacity - pooled.writeOffset)
            {
                const NSUInteger baseIndex = pooled.writeOffset;
                pooled.writeOffset += requiredCount;
                pooled.idleFrames = 0;
                ++slot.stats.indirectCommandBuffersReused;
                if (outBaseIndex)
                    *outBaseIndex = baseIndex;
                if (capacityOut)
                    *capacityOut = pooled.capacity;
                return pooled.commandBuffer;
            }
        }

        // Suballocate multiple counted indirect draws from the same ICB within a
        // frame slot so batched compute ICB fills never collide.
        NSUInteger capacity = 256;
        while (capacity < requiredCount && capacity <= std::numeric_limits<NSUInteger>::max() / 2)
            capacity <<= 1;
        if (capacity < requiredCount)
            capacity = requiredCount;

        id<MTLIndirectCommandBuffer> commandBuffer =
            [m_Context.device newIndirectCommandBufferWithDescriptor:descriptor
                                                     maxCommandCount:capacity
                                                            options:MTLResourceStorageModePrivate];
        if (!commandBuffer)
        {
            m_Context.error("[metal3] failed to allocate transient indirect command buffer");
            return nil;
        }
        if (m_State->residencyManager)
            m_State->residencyManager->addAllocation(commandBuffer);

        PooledIndirectCommandBuffer pooled;
        pooled.key = key;
        pooled.capacity = capacity;
        pooled.writeOffset = requiredCount;
        pooled.commandBuffer = commandBuffer;
        pooled.idleFrames = 0;
        slot.indirectCommandBuffers.push_back(pooled);
        ++slot.stats.indirectCommandBuffersCreated;
        if (outBaseIndex)
            *outBaseIndex = 0;
        if (wasCreated)
            *wasCreated = true;
        if (capacityOut)
            *capacityOut = capacity;
        return commandBuffer;
    }

    CommandList::CommandList(class Device* device, const MTL3Context& context, const CommandListParameters& params)
        : m_Context(context)
            , m_Device(device)
            , m_UploadManager(context, params.uploadChunkSize, 0, false)
            , m_ArgumentTableManager(context, c_ArgumentTablePageSize, 0, false,
                c_ArgumentTablePageSize, c_ArgumentTableInitialPageCount)
            , m_PersistentArgumentTableCache(context)
            , m_TransientIndirectResources(context)
            , m_Desc(params) {}
        
    CommandList::~CommandList() {};

    Object CommandList::getNativeObject(ObjectType objectType)
    {
        switch (objectType)
        {
        case ObjectTypes::Nvrhi_Metal3_CommandList:
            return Object(this);
        default:
            return nullptr;
        }
    }

    id<MTLCommandBuffer> CommandList::getNativeCommandBuffer()
    {
        return trackedCmdBuffer;
    }

    id<MTLCommandBuffer> CommandList::takePendingCommandBuffer()
    {
        id<MTLCommandBuffer> cb = m_PendingSubmitCommandBuffer;
        m_PendingSubmitCommandBuffer = nil;
        return cb;
    }

    void CommandList::setTracyGpuScope(const char* name, const char* file, const char* function, uint32_t line, void* context)
    {
        m_TracyGpuScope.name = name;
        m_TracyGpuScope.file = file;
        m_TracyGpuScope.function = function;
        m_TracyGpuScope.line = line;
        m_TracyGpuScope.context = context;
        m_TracyGpuScope.active = name && file && function && context;
    }

    void CommandList::clearTracyGpuScope()
    {
        m_TracyGpuScope = TracyGpuScopeDesc{};
    }

#if defined(NVRHI_METAL3_WITH_TRACY) && defined(TRACY_ENABLE)
    tracy::SourceLocationData* CommandList::getOrCreateTracySourceLocation()
    {
        if (!m_TracyGpuScope.active)
            return nullptr;

        for (const auto& sourceLocation : m_TracySourceLocations)
        {
            if (sourceLocation->line == m_TracyGpuScope.line &&
                (sourceLocation->name == m_TracyGpuScope.name ||
                 std::strcmp(sourceLocation->name ? sourceLocation->name : "", m_TracyGpuScope.name ? m_TracyGpuScope.name : "") == 0) &&
                (sourceLocation->file == m_TracyGpuScope.file ||
                 std::strcmp(sourceLocation->file ? sourceLocation->file : "", m_TracyGpuScope.file ? m_TracyGpuScope.file : "") == 0) &&
                (sourceLocation->function == m_TracyGpuScope.function ||
                 std::strcmp(sourceLocation->function ? sourceLocation->function : "", m_TracyGpuScope.function ? m_TracyGpuScope.function : "") == 0))
                return sourceLocation.get();
        }

        auto sourceLocation = std::make_unique<tracy::SourceLocationData>();
        sourceLocation->name = m_TracyGpuScope.name;
        sourceLocation->function = m_TracyGpuScope.function;
        sourceLocation->file = m_TracyGpuScope.file;
        sourceLocation->line = m_TracyGpuScope.line;
        sourceLocation->color = 0;

        tracy::SourceLocationData* ptr = sourceLocation.get();
        m_TracySourceLocations.push_back(std::move(sourceLocation));
        return ptr;
    }

    void CommandList::beginTracyRenderEncoderZone(MTLRenderPassDescriptor* desc)
    {
        if (!desc || !m_TracyGpuScope.active || !m_TracyGpuScope.context)
            return;
#ifdef TRACY_ON_DEMAND
        if (!tracy::GetProfiler().IsConnected())
            return;
#endif

        tracy::SourceLocationData* sourceLocation = getOrCreateTracySourceLocation();
        if (!sourceLocation)
            return;

        m_TracyEncoderScope.emplace(static_cast<TracyMetalCtx*>(m_TracyGpuScope.context), desc, sourceLocation, true);
    }

    void CommandList::beginTracyComputeEncoderZone(MTLComputePassDescriptor* desc)
    {
        if (!desc || !m_TracyGpuScope.active || !m_TracyGpuScope.context)
            return;
#ifdef TRACY_ON_DEMAND
        if (!tracy::GetProfiler().IsConnected())
            return;
#endif

        tracy::SourceLocationData* sourceLocation = getOrCreateTracySourceLocation();
        if (!sourceLocation)
            return;

        m_TracyEncoderScope.emplace(static_cast<TracyMetalCtx*>(m_TracyGpuScope.context), desc, sourceLocation, true);
    }
#endif

    void CommandList::endEncoding()
    {
        if (m_RenderEncoder)
        {
            [m_RenderEncoder endEncoding];
            m_RenderEncoder = nil;
            m_RenderEncoderFramebuffer = nullptr;
            m_RenderEncoderState.reset();
            m_RenderEncoderUsedBindingSets.clear();
            m_RenderEncoderBlitTexturesSyncedStages = 0;
        }
        if (m_ComputeEncoder)
        {
            [m_ComputeEncoder endEncoding];
            m_ComputeEncoder = nil;
            m_ComputeEncoderUsedBindingSets.clear();
            m_ComputeEncoderBlitTexturesSynced = false;
        }
        if (m_BlitEncoder)
        {
            [m_BlitEncoder endEncoding];
            m_BlitEncoder = nil;
        }
#if defined(NVRHI_METAL3_WITH_TRACY) && defined(TRACY_ENABLE)
        m_TracyEncoderScope.reset();
#endif
    }

    // crates a new command buffer, invalidates compute and graphics state, and the encoders
    void CommandList::open()
    {
        @autoreleasepool
        {
            if (m_Device)
                static_cast<Device*>(m_Device)->flushPendingCommandBuffer();

            m_ReferencedBindingSets.clear();
            m_ReferencedBindingSetPtrs.clear();
            m_ReferencedNativeBuffers.clear();
            m_ReferencedNativeResources.clear();
            m_TransientArgumentTableCache.clear();
            m_PendingColorClears.clear();
            m_PendingDepthClears.clear();
            m_PendingIndirectDraws.clear();
            m_PendingIndirectFramebuffer = nullptr;
            m_BlitWrittenTextures.clear();
            m_RenderEncoderUsedBindingSets.clear();
            m_ComputeEncoderUsedBindingSets.clear();
            m_RenderEncoderBlitTexturesSyncedStages = 0;
            m_ComputeEncoderBlitTexturesSynced = false;
            m_RenderEncoderState.reset();

            m_UploadManager.beginCommandBuffer();
            m_ArgumentTableManager.beginCommandBuffer();
            m_PersistentArgumentTableCache.beginCommandBuffer();
            m_TransientIndirectResources.beginCommandBuffer();
            m_ArgumentTableAllocationCount = 0;
            m_ArgumentTablePageCountAtOpen = m_ArgumentTableManager.getChunkCount();
            m_VolatileBufferAllocations.clear();
            m_PendingSubmitCommandBuffer = nil;
            trackedCmdBuffer = [m_Context.commonQueue commandBuffer];
            m_CurrentGraphicsStateValid = false;
            m_GraphicsStateDirty = false;
            m_CurrentComputeStateValid = false;
            m_GeometryEmulationDrawStateValid = false;
            m_GeometryEmulationVertexBuffers = nil;
            m_GeometryEmulationVertexBuffersOffset = 0;
            m_RenderEncoder = nil;
            m_ComputeEncoder = nil;
            m_BlitEncoder = nil;
            m_RenderEncoderFramebuffer = nullptr;
            m_ActiveTimerQuery = nullptr;
        }
    }

    // Finalizes recording and stages trackedCmdBuffer for Device::executeCommandLists().
    void CommandList::close()
    {
        @autoreleasepool
        {
            flushPendingIndirectDraws();
            flushPendingClears();
            endEncoding();
            m_UploadManager.submitCommandBuffer(trackedCmdBuffer);
            m_ArgumentTableManager.submitCommandBuffer(trackedCmdBuffer);
            m_PersistentArgumentTableCache.submitCommandBuffer(trackedCmdBuffer);
            if (indirectResourceStatsEnabled())
            {
                const TransientIndirectResourcePool::Stats stats = m_TransientIndirectResources.getActiveStats();
                m_Context.info("[metal3] indirect resources: shared_pages=" +
                    std::to_string(stats.sharedPageCount) +
                    " private_pages=" + std::to_string(stats.privatePageCount) +
                    " shared_pages_created=" + std::to_string(stats.sharedPagesCreated) +
                    " private_pages_created=" + std::to_string(stats.privatePagesCreated) +
                    " bytes_reserved=" + std::to_string(stats.bytesReserved) +
                    " icbs_reused=" + std::to_string(stats.indirectCommandBuffersReused) +
                    " icbs_created=" + std::to_string(stats.indirectCommandBuffersCreated) +
                    " overflow_slot=" + std::to_string(stats.usedOverflowSlot ? 1 : 0));
            }
            m_TransientIndirectResources.submitCommandBuffer(trackedCmdBuffer);
            if (argumentTableStatsEnabled())
            {
                const size_t pageCount = m_ArgumentTableManager.getChunkCount();
                m_Context.info("[metal3] argument-table frame: tables=" +
                    std::to_string(m_ArgumentTableAllocationCount) +
                    " pages=" + std::to_string(pageCount) +
                    " new_pages=" + std::to_string(pageCount - m_ArgumentTablePageCountAtOpen) +
                    " persistent_pages=" + std::to_string(m_PersistentArgumentTableCache.getPageCount()));
            }
            m_PendingSubmitCommandBuffer = trackedCmdBuffer;
            trackedCmdBuffer = nil;
        }
    }

    void CommandList::clearState()
    {
        flushPendingIndirectDraws();
        m_CurrentGraphicsState = GraphicsState();
        m_CurrentComputeState = ComputeState();
        m_CurrentGraphicsStateValid = false;
        m_GraphicsStateDirty = false;
        m_CurrentComputeStateValid = false;
        m_GeometryEmulationDrawStateValid = false;
        m_GeometryEmulationVertexBuffers = nil;
        m_GeometryEmulationVertexBuffersOffset = 0;
        endEncoding();
    }

    void CommandList::flushPendingClears()
    {
        if (m_PendingColorClears.empty() && m_PendingDepthClears.empty())
            return;

        @autoreleasepool
        {
            endEncoding();

            for (const PendingColorClear& clear : m_PendingColorClears)
            {
                MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
                MTLRenderPassColorAttachmentDescriptor* attachment = rp.colorAttachments[0];
                attachment.texture = clear.texture;
                attachment.level = clear.mip;
                attachment.slice = clear.slice;
                attachment.loadAction = MTLLoadActionClear;
                attachment.storeAction = MTLStoreActionStore;
                attachment.clearColor = clear.color;

                attachTimerQuery(rp);
                id<MTLRenderCommandEncoder> encoder = [trackedCmdBuffer renderCommandEncoderWithDescriptor:rp];
                if (encoder)
                    [encoder endEncoding];
            }
            m_PendingColorClears.clear();

            for (const PendingDepthClear& clear : m_PendingDepthClears)
            {
                MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.depthAttachment.texture = clear.texture;
                rp.depthAttachment.level = clear.mip;
                rp.depthAttachment.slice = clear.slice;
                rp.depthAttachment.loadAction = MTLLoadActionClear;
                rp.depthAttachment.storeAction = MTLStoreActionStore;
                rp.depthAttachment.clearDepth = clear.depth;

                attachTimerQuery(rp);
                id<MTLRenderCommandEncoder> encoder = [trackedCmdBuffer renderCommandEncoderWithDescriptor:rp];
                if (encoder)
                    [encoder endEncoding];
            }
            m_PendingDepthClears.clear();
        }
    }

    void CommandList::flushPendingClearsForTexture(id<MTLTexture> texture)
    {
        if (!texture || (m_PendingColorClears.empty() && m_PendingDepthClears.empty()))
            return;

        id<MTLTexture> parentTex = texture.parentTexture ?: texture;
        bool matched = false;
        for (const PendingColorClear& clear : m_PendingColorClears)
        {
            if (clear.texture == texture || clear.texture == parentTex)
            {
                matched = true;
                break;
            }
        }
        if (!matched)
        {
            for (const PendingDepthClear& clear : m_PendingDepthClears)
            {
                if (clear.texture == texture || clear.texture == parentTex)
                {
                    matched = true;
                    break;
                }
            }
        }
        if (!matched)
            return;

        @autoreleasepool
        {
            endEncoding();
            for (auto it = m_PendingColorClears.begin(); it != m_PendingColorClears.end(); )
            {
                if (it->texture == texture || it->texture == parentTex)
                {
                    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    MTLRenderPassColorAttachmentDescriptor* attachment = rp.colorAttachments[0];
                    attachment.texture = it->texture;
                    attachment.level = it->mip;
                    attachment.slice = it->slice;
                    attachment.loadAction = MTLLoadActionClear;
                    attachment.storeAction = MTLStoreActionStore;
                    attachment.clearColor = it->color;

                    attachTimerQuery(rp);
                    id<MTLRenderCommandEncoder> encoder = [trackedCmdBuffer renderCommandEncoderWithDescriptor:rp];
                    if (encoder)
                        [encoder endEncoding];
                    it = m_PendingColorClears.erase(it);
                }
                else
                {
                    ++it;
                }
            }

            for (auto it = m_PendingDepthClears.begin(); it != m_PendingDepthClears.end(); )
            {
                if (it->texture == texture || it->texture == parentTex)
                {
                    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.depthAttachment.texture = it->texture;
                    rp.depthAttachment.level = it->mip;
                    rp.depthAttachment.slice = it->slice;
                    rp.depthAttachment.loadAction = MTLLoadActionClear;
                    rp.depthAttachment.storeAction = MTLStoreActionStore;
                    rp.depthAttachment.clearDepth = it->depth;

                    attachTimerQuery(rp);
                    id<MTLRenderCommandEncoder> encoder = [trackedCmdBuffer renderCommandEncoderWithDescriptor:rp];
                    if (encoder)
                        [encoder endEncoding];
                    it = m_PendingDepthClears.erase(it);
                }
                else
                {
                    ++it;
                }
            }
        }
    }

    void CommandList::flushPendingClearsForComputeBindings(const BindingSetVector& bindingSets)
    {
        if (m_PendingColorClears.empty() && m_PendingDepthClears.empty())
            return;

        for (IBindingSet* bs : bindingSets)
        {
            auto* set = static_cast<BindingSet*>(bs);
            if (!set)
                continue;
            for (id<MTLResource> res : set->uniqueHazardTrackedReadResources)
            {
                if ([res conformsToProtocol:@protocol(MTLTexture)])
                    flushPendingClearsForTexture((id<MTLTexture>)res);
            }
            for (id<MTLResource> res : set->uniqueReadWriteResources)
            {
                if ([res conformsToProtocol:@protocol(MTLTexture)])
                    flushPendingClearsForTexture((id<MTLTexture>)res);
            }
        }
    }

    void CommandList::clearTextureFloat(ITexture* t, TextureSubresourceSet subresources, const Color& clearColor)
    {
        auto* texture = static_cast<Texture*>(t);
        if (!texture || !texture->texture)
            return;

        if (!texture->desc.isRenderTarget)
        {
            m_Context.error("[nvrhi] clearTextureFloat requires isRenderTarget on Metal.");
            return;
        }

        const TextureSubresourceSet resolved = subresources.resolve(texture->desc, false);
        if (resolved.numMipLevels == 0 || resolved.numArraySlices == 0)
            return;

        flushPendingIndirectDraws();
        endEncoding();

        const MTLClearColor mtlColor = MTLClearColorMake(clearColor.r, clearColor.g, clearColor.b, clearColor.a);
        for (MipLevel mip = resolved.baseMipLevel;
             mip < resolved.baseMipLevel + resolved.numMipLevels;
             ++mip)
        {
            for (ArraySlice slice = resolved.baseArraySlice;
                 slice < resolved.baseArraySlice + resolved.numArraySlices;
                 ++slice)
            {
                bool updated = false;
                for (PendingColorClear& pending : m_PendingColorClears)
                {
                    if (pending.texture == texture->texture && pending.mip == mip && pending.slice == slice)
                    {
                        pending.color = mtlColor;
                        updated = true;
                        break;
                    }
                }
                if (!updated)
                    m_PendingColorClears.push_back(PendingColorClear{ texture->texture, mip, slice, mtlColor });
            }
        }
    }
    
    void CommandList::clearDepthStencilTexture(ITexture* t, TextureSubresourceSet subresources, bool clearDepth, float depth, bool clearStencil, uint8_t stencil)
    {
        (void)clearStencil; (void)stencil;
        auto* texture = static_cast<Texture*>(t);
        if (!texture || !texture->texture || !clearDepth)
            return;

        const TextureSubresourceSet resolved = subresources.resolve(texture->desc, false);
        if (resolved.numMipLevels == 0 || resolved.numArraySlices == 0)
            return;

        flushPendingIndirectDraws();
        endEncoding();

        for (MipLevel mip = resolved.baseMipLevel;
             mip < resolved.baseMipLevel + resolved.numMipLevels;
             ++mip)
        {
            for (ArraySlice slice = resolved.baseArraySlice;
                 slice < resolved.baseArraySlice + resolved.numArraySlices;
                 ++slice)
            {
                bool updated = false;
                for (PendingDepthClear& pending : m_PendingDepthClears)
                {
                    if (pending.texture == texture->texture && pending.mip == mip && pending.slice == slice)
                    {
                        pending.depth = double(depth);
                        updated = true;
                        break;
                    }
                }
                if (!updated)
                    m_PendingDepthClears.push_back(PendingDepthClear{ texture->texture, mip, slice, double(depth) });
            }
        }
    }

    void CommandList::clearTextureUInt(ITexture* t, TextureSubresourceSet subresources, uint32_t clearColor)
    {
        Color color(float(clearColor), 0.f, 0.f, 0.f);
        clearTextureFloat(t, subresources, color);
    }

    void CommandList::copyTexture(ITexture* dest, const TextureSlice& destSlice, ITexture* src, const TextureSlice& srcSlice)
    {
        auto* d = static_cast<Texture*>(dest);
        auto* s = static_cast<Texture*>(src);
        if (!d || !s || !d->texture || !s->texture)
            return;

        const TextureSlice ds = destSlice.resolve(d->desc);
        const TextureSlice ss = srcSlice.resolve(s->desc);
        const uint32_t srcMipWidth = std::max(1u, s->desc.width >> ss.mipLevel);
        const uint32_t srcMipHeight = std::max(1u, s->desc.height >> ss.mipLevel);
        const uint32_t srcMipDepth = s->desc.dimension == TextureDimension::Texture3D
            ? std::max(1u, s->desc.depth >> ss.mipLevel)
            : 1u;
        const uint32_t dstMipWidth = std::max(1u, d->desc.width >> ds.mipLevel);
        const uint32_t dstMipHeight = std::max(1u, d->desc.height >> ds.mipLevel);
        const uint32_t dstMipDepth = d->desc.dimension == TextureDimension::Texture3D
            ? std::max(1u, d->desc.depth >> ds.mipLevel)
            : 1u;

        if (ss.x >= srcMipWidth || ss.y >= srcMipHeight || ss.z >= srcMipDepth ||
            ds.x >= dstMipWidth || ds.y >= dstMipHeight || ds.z >= dstMipDepth)
            return;

        const MTLSize copySize = MTLSizeMake(
            std::min({ ss.width, ds.width, srcMipWidth - ss.x, dstMipWidth - ds.x }),
            std::min({ ss.height, ds.height, srcMipHeight - ss.y, dstMipHeight - ds.y }),
            std::min({ ss.depth, ds.depth, srcMipDepth - ss.z, dstMipDepth - ds.z }));

        if (copySize.width == 0 || copySize.height == 0 || copySize.depth == 0)
            return;

        flushPendingIndirectDraws();
        flushPendingClearsForTexture(s->texture);
        flushPendingClearsForTexture(d->texture);

        id<MTLBlitCommandEncoder> blit = getOrCreateBlitEncoder();
        [blit copyFromTexture:s->texture
                  sourceSlice:ss.arraySlice
                  sourceLevel:ss.mipLevel
                 sourceOrigin:MTLOriginMake(ss.x, ss.y, ss.z)
                   sourceSize:copySize
                    toTexture:d->texture
             destinationSlice:ds.arraySlice
             destinationLevel:ds.mipLevel
            destinationOrigin:MTLOriginMake(ds.x, ds.y, ds.z)];

        if (d->ownsTexture && !d->desc.isRenderTarget && !d->desc.isUAV)
        {
            if (std::find(m_BlitWrittenTextures.begin(), m_BlitWrittenTextures.end(), (id<MTLResource>)d->texture) == m_BlitWrittenTextures.end())
                m_BlitWrittenTextures.push_back(d->texture);
            m_RenderEncoderBlitTexturesSyncedStages = 0;
            m_ComputeEncoderBlitTexturesSynced = false;
        }
    }

    /*
     * writeTexture computes packed row layout, asks for upload memory, writes rows into it, then does:
        copyFromBuffer:upload.buffer
        sourceOffset:upload.offset
        sourceBytesPerRow:naturalRowPitch
        sourceBytesPerImage:naturalBytesPerImage
        toTexture:texture->texture
     * So textures also avoid per-upload Metal buffer allocation.
    */
    void CommandList::writeTexture(ITexture* dest, uint32_t arraySlice, uint32_t mipLevel, const void* data, size_t rowPitch, size_t depthPitch)
    {
        auto* texture = static_cast<Texture*>(dest);
        if (!texture || !texture->texture || !data)
            return;

        const TextureDesc& desc = texture->desc;
        if (mipLevel >= desc.mipLevels || arraySlice >= desc.arraySize)
            return;

        const FormatInfo& formatInfo = getFormatInfo(desc.format);
        const uint32_t mipWidth = std::max(1u, desc.width >> mipLevel);
        const uint32_t mipHeight = std::max(1u, desc.height >> mipLevel);
        const uint32_t mipDepth = desc.dimension == TextureDimension::Texture3D
            ? std::max(1u, desc.depth >> mipLevel)
            : 1u;

        // Metal's buffer-to-texture copy describes rows in bytes, but NVRHI rowPitch
        // describes the caller's source layout. For block-compressed formats, one
        // logical row is a row of compression blocks, not pixels, so compute the
        // tightly packed GPU row size from block columns and bytes per block.
        const uint32_t blockCols = (mipWidth + formatInfo.blockSize - 1u) / formatInfo.blockSize;
        const uint32_t blockRows = (mipHeight + formatInfo.blockSize - 1u) / formatInfo.blockSize;
        const size_t naturalRowPitch = size_t(blockCols) * formatInfo.bytesPerBlock;

        if (rowPitch == 0)
            rowPitch = naturalRowPitch;
        if (rowPitch < naturalRowPitch)
            return;

        const size_t naturalBytesPerImage = naturalRowPitch * blockRows;
        if (depthPitch == 0)
            depthPitch = rowPitch * blockRows;
        if (depthPitch < rowPitch * blockRows)
            return;

        const size_t copySize = naturalBytesPerImage * mipDepth;
        UploadAllocation upload = m_UploadManager.suballocate(copySize, 256);
        if (!upload.buffer || !upload.cpuAddress)
            return;

        // pack only the meaningful row bytes into the upload buffer. The caller's
        // rows/depth slices may include padding, while the Metal copy below uses a
        // tightly packed sourceBytesPerRow/sourceBytesPerImage layout.
        auto* destBytes = static_cast<uint8_t*>(upload.cpuAddress);
        const auto* srcBytes = static_cast<const uint8_t*>(data);
        for (uint32_t z = 0; z < mipDepth; ++z)
        {
            uint8_t* destImage = destBytes + naturalBytesPerImage * z;
            const uint8_t* srcImage = srcBytes + depthPitch * z;
            if (rowPitch == naturalRowPitch)
            {
                memcpy(destImage, srcImage, naturalBytesPerImage);
            }
            else
            {
                for (uint32_t row = 0; row < blockRows; ++row)
                    memcpy(destImage + naturalRowPitch * row, srcImage + rowPitch * row, naturalRowPitch);
            }
        }

        flushPendingIndirectDraws();
        flushPendingClearsForTexture(texture->texture);
        id<MTLBlitCommandEncoder> blit = getOrCreateBlitEncoder();
        [blit copyFromBuffer:upload.buffer
                 sourceOffset:upload.offset
            sourceBytesPerRow:naturalRowPitch
          sourceBytesPerImage:naturalBytesPerImage
                   sourceSize:MTLSizeMake(mipWidth, mipHeight, mipDepth)
                    toTexture:texture->texture
             destinationSlice:arraySlice
             destinationLevel:mipLevel
            destinationOrigin:MTLOriginMake(0, 0, 0)];

        if (texture->ownsTexture && !desc.isRenderTarget && !desc.isUAV)
        {
            if (std::find(m_BlitWrittenTextures.begin(), m_BlitWrittenTextures.end(), (id<MTLResource>)texture->texture) == m_BlitWrittenTextures.end())
                m_BlitWrittenTextures.push_back(texture->texture);
            m_RenderEncoderBlitTexturesSyncedStages = 0;
            m_ComputeEncoderBlitTexturesSynced = false;
        }
    }

    void CommandList::resolveTexture(ITexture* dest, const TextureSubresourceSet& dstSubresources, ITexture* src, const TextureSubresourceSet& srcSubresources)
    {
        auto* d = static_cast<Texture*>(dest);
        auto* s = static_cast<Texture*>(src);
        if (!d || !s || !d->texture || !s->texture)
            return;

        if (s->desc.sampleCount <= 1 || d->desc.sampleCount != 1 || s->desc.format != d->desc.format)
            return;

        const FormatInfo& formatInfo = getFormatInfo(d->desc.format);
        if (formatInfo.kind == FormatKind::DepthStencil)
            return;

        // NVRHI resolveTexture can target a range of mip levels and array slices.
        // Metal resolves one attachment subresource per render pass, so resolve
        // both ranges first and then issue one tiny render pass for each pair.
        const TextureSubresourceSet dstSR = dstSubresources.resolve(d->desc, false);
        const TextureSubresourceSet srcSR = srcSubresources.resolve(s->desc, false);
        if (dstSR.numArraySlices != srcSR.numArraySlices || dstSR.numMipLevels != srcSR.numMipLevels)
            return;

        flushPendingIndirectDraws();
        flushPendingClearsForTexture(s->texture);
        flushPendingClearsForTexture(d->texture);
        endEncoding();

        @autoreleasepool
        {
            for (ArraySlice arrayIndex = 0; arrayIndex < dstSR.numArraySlices; ++arrayIndex)
            {
                for (MipLevel mipLevel = 0; mipLevel < dstSR.numMipLevels; ++mipLevel)
                {
                    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    MTLRenderPassColorAttachmentDescriptor* colorAttachment = rp.colorAttachments[0];
                    colorAttachment.texture = s->texture;
                    colorAttachment.level = mipLevel + srcSR.baseMipLevel;
                    colorAttachment.slice = arrayIndex + srcSR.baseArraySlice;
                    colorAttachment.loadAction = MTLLoadActionLoad;
                    colorAttachment.storeAction = MTLStoreActionMultisampleResolve;
                    colorAttachment.resolveTexture = d->texture;
                    colorAttachment.resolveLevel = mipLevel + dstSR.baseMipLevel;
                    colorAttachment.resolveSlice = arrayIndex + dstSR.baseArraySlice;

                    attachTimerQuery(rp);
                    id<MTLRenderCommandEncoder> encoder = [trackedCmdBuffer renderCommandEncoderWithDescriptor:rp];
                    [encoder endEncoding];
                }
            }
        }
    }

    void CommandList::writeBuffer(IBuffer* b, const void* data, size_t dataSize, uint64_t destOffsetBytes)
    {
        auto* buffer = static_cast<Buffer*>(b);
        if (!buffer || !data || dataSize == 0)
            return;

        if (destOffsetBytes > buffer->desc.byteSize || dataSize > buffer->desc.byteSize - destOffsetBytes)
            return;

        flushPendingIndirectDraws();

        // if isVolatile, write into the CPU-GPU shared mem directly and return
        if (buffer->desc.isVolatile)
        {
            UploadAllocation allocation = m_UploadManager.suballocate(dataSize, 256);
            if (!allocation.buffer || !allocation.cpuAddress)
                return;

            memcpy(allocation.cpuAddress, data, dataSize);
            VolatileBufferAllocation record;
            record.allocation = allocation;
            record.writtenSize = dataSize;
            m_VolatileBufferAllocations[buffer] = record;
            return;
        }

        if (!buffer->buffer)
            return;

        // if not volatile, for normal buffer, CPU writes into upload shared memory, and then perform blit op
        UploadAllocation upload = m_UploadManager.suballocate(dataSize, 256);
        if (!upload.buffer || !upload.cpuAddress)
            return;

        memcpy(upload.cpuAddress, data, dataSize);

        id<MTLBlitCommandEncoder> blit = getOrCreateBlitEncoder();
        [blit copyFromBuffer:upload.buffer
                sourceOffset:upload.offset
                    toBuffer:buffer->buffer
           destinationOffset:NSUInteger(destOffsetBytes)
                        size:NSUInteger(dataSize)];
    }

    void CommandList::clearBufferUInt(IBuffer* b, uint32_t clearValue)
    {
        auto* buffer = static_cast<Buffer*>(b);
        if (!buffer || !buffer->buffer)
            return;

        const size_t clearSize = size_t(buffer->desc.byteSize);
        if (clearSize == 0)
            return;

        flushPendingIndirectDraws();

        if (clearValue == 0)
        {
            id<MTLBlitCommandEncoder> blit = getOrCreateBlitEncoder();
            [blit fillBuffer:buffer->buffer
                       range:NSMakeRange(0, NSUInteger(buffer->desc.byteSize))
                       value:0];
            return;
        }
        // repeatable pattern does the same style blit
        const uint8_t bytePattern = uint8_t(clearValue & 0xffu);
        const bool isRepeatedBytePattern = clearValue == uint32_t(bytePattern) * 0x01010101u;
        if (isRepeatedBytePattern)
        {
            id<MTLBlitCommandEncoder> blit = getOrCreateBlitEncoder();
            [blit fillBuffer:buffer->buffer
                       range:NSMakeRange(0, NSUInteger(clearSize))
                       value:bytePattern];
            return;
        }

        // if no repeatable pattern, perform the copy from buffer with UploadManager
        const size_t wordCount = clearSize / sizeof(uint32_t);
        const size_t uploadSize = wordCount * sizeof(uint32_t);
        if (uploadSize == 0)
            return;

        UploadAllocation upload = m_UploadManager.suballocate(uploadSize, 256);
        if (!upload.buffer || !upload.cpuAddress)
            return;

        uint32_t* words = static_cast<uint32_t*>(upload.cpuAddress);
        for (size_t i = 0; i < wordCount; ++i)
            words[i] = clearValue;

        id<MTLBlitCommandEncoder> blit = getOrCreateBlitEncoder();
        [blit copyFromBuffer:upload.buffer
                sourceOffset:upload.offset
                    toBuffer:buffer->buffer
           destinationOffset:0
                        size:NSUInteger(uploadSize)];
    }

    void CommandList::copyBuffer(IBuffer* dest, uint64_t destOffsetBytes, IBuffer* src, uint64_t srcOffsetBytes, uint64_t dataSizeBytes)
    {
        auto* d = static_cast<Buffer*>(dest);
        auto* s = static_cast<Buffer*>(src);
        if (!d || !s || !d->buffer || !s->buffer || dataSizeBytes == 0)
            return;
        // volatile buffers should always be handled with cmdList.writeBuffer, not copyBuffer
        if (d->desc.isVolatile || s->desc.isVolatile)
            return;

        if (srcOffsetBytes > s->desc.byteSize || dataSizeBytes > s->desc.byteSize - srcOffsetBytes)
            return;

        if (destOffsetBytes > d->desc.byteSize || dataSizeBytes > d->desc.byteSize - destOffsetBytes)
            return;

        flushPendingIndirectDraws();

        id<MTLBlitCommandEncoder> blit = getOrCreateBlitEncoder();
        [blit copyFromBuffer:s->buffer
                sourceOffset:NSUInteger(srcOffsetBytes)
                    toBuffer:d->buffer
           destinationOffset:NSUInteger(destOffsetBytes)
                        size:NSUInteger(dataSizeBytes)];
    }

    void CommandList::setGraphicsState(const GraphicsState& state)
    {
        // Defer opening/reconfiguring m_RenderEncoder until an actual draw* call.
        // This avoids empty render passes and double state application before
        // drawIndexedIndirectCount() compute ICB fills.
        m_CurrentGraphicsState = state;
        m_CurrentGraphicsStateValid = true;
        m_GraphicsStateDirty = true;
    }

    id<MTLRenderCommandEncoder> CommandList::ensureRenderEncoderAndApplyState()
    {
        flushPendingIndirectDraws();
        if (!m_CurrentGraphicsStateValid)
            return nil;

        id<MTLRenderCommandEncoder> encoder = getOrCreateRenderEncoder();
        auto* pipeline = static_cast<GraphicsPipeline*>(m_CurrentGraphicsState.pipeline);
        if (!encoder || !pipeline)
            return nil;

        if (m_GraphicsStateDirty || !m_RenderEncoderState.valid)
        {
            applyGraphicsStateToEncoder(encoder, m_CurrentGraphicsState);
            m_GraphicsStateDirty = false;
        }
        return encoder;
    }

    id<MTLRenderCommandEncoder> CommandList::getOrCreateRenderEncoder()
    {
        auto* framebuffer = static_cast<Framebuffer*>(m_CurrentGraphicsState.framebuffer);
        if (m_RenderEncoder && m_RenderEncoderFramebuffer == framebuffer)
            return m_RenderEncoder;

        // Changing render targets is a real render-pass break. Do not end an
        // otherwise compatible pass just because its pipeline or bindings
        // changed: those can be rebound on the existing encoder.
        endEncoding();

        if (!framebuffer)
        {
            if (traceMetalRuntime())
                m_Context.warning("[metal3-trace] render encoder requested without framebuffer");
            return nil;
        }

        @autoreleasepool
        {
            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            for (NSUInteger index = 0; index < framebuffer->desc.colorAttachments.size(); ++index)
            {
                const auto& attachment = framebuffer->desc.colorAttachments[index];
                auto* texture = static_cast<Texture*>(framebuffer->desc.colorAttachments[index].texture);
                id<MTLTexture> nativeTex = texture ? texture->texture : nil;
                const MipLevel mip = attachment.subresources.baseMipLevel;
                const ArraySlice slice = attachment.subresources.baseArraySlice;
                rp.colorAttachments[index].texture = nativeTex;
                rp.colorAttachments[index].level = mip;
                rp.colorAttachments[index].slice = slice;
                rp.colorAttachments[index].loadAction = MTLLoadActionLoad;
                rp.colorAttachments[index].storeAction = MTLStoreActionStore;

                if (nativeTex && !m_PendingColorClears.empty())
                {
                    for (auto it = m_PendingColorClears.begin(); it != m_PendingColorClears.end(); ++it)
                    {
                        if (it->texture == nativeTex && it->mip == mip && it->slice == slice)
                        {
                            rp.colorAttachments[index].loadAction = MTLLoadActionClear;
                            rp.colorAttachments[index].clearColor = it->color;
                            m_PendingColorClears.erase(it);
                            break;
                        }
                    }
                }
            }
            if (framebuffer->desc.depthAttachment.texture)
            {
                const auto& attachment = framebuffer->desc.depthAttachment;
                auto* depth = static_cast<Texture*>(framebuffer->desc.depthAttachment.texture);
                id<MTLTexture> nativeDepth = depth ? depth->texture : nil;
                const MipLevel mip = attachment.subresources.baseMipLevel;
                const ArraySlice slice = attachment.subresources.baseArraySlice;
                rp.depthAttachment.texture = nativeDepth;
                rp.depthAttachment.level = mip;
                rp.depthAttachment.slice = slice;
                rp.depthAttachment.loadAction = MTLLoadActionLoad;
                rp.depthAttachment.storeAction = MTLStoreActionStore;

                if (nativeDepth && !m_PendingDepthClears.empty())
                {
                    for (auto it = m_PendingDepthClears.begin(); it != m_PendingDepthClears.end(); ++it)
                    {
                        if (it->texture == nativeDepth && it->mip == mip && it->slice == slice)
                        {
                            rp.depthAttachment.loadAction = MTLLoadActionClear;
                            rp.depthAttachment.clearDepth = it->depth;
                            m_PendingDepthClears.erase(it);
                            break;
                        }
                    }
                }
            }
            attachTimerQuery(rp);
#if defined(NVRHI_METAL3_WITH_TRACY) && defined(TRACY_ENABLE)
            beginTracyRenderEncoderZone(rp);
#endif

            m_RenderEncoder = [trackedCmdBuffer renderCommandEncoderWithDescriptor:rp];
            m_RenderEncoderFramebuffer = framebuffer;
            m_RenderEncoderState.reset();
            m_RenderEncoderUsedBindingSets.clear();
            m_RenderEncoderBlitTexturesSyncedStages = 0;
            if (!m_RenderEncoder)
            {
                m_RenderEncoderFramebuffer = nullptr;
                m_Context.error("[metal3-trace] failed to create render command encoder");
            }
        }
        return m_RenderEncoder;
    }

    id<MTLComputeCommandEncoder> CommandList::getOrCreateComputeEncoder()
    {
        if (m_ComputeEncoder)
            return m_ComputeEncoder;
        endEncoding();
        @autoreleasepool
        {
            MTLComputePassDescriptor* cp = [MTLComputePassDescriptor computePassDescriptor];
            attachTimerQuery(cp);
#if defined(NVRHI_METAL3_WITH_TRACY) && defined(TRACY_ENABLE)
            beginTracyComputeEncoderZone(cp);
#endif
            m_ComputeEncoder = [trackedCmdBuffer computeCommandEncoderWithDescriptor:cp];
            m_ComputeEncoderUsedBindingSets.clear();
            m_ComputeEncoderBlitTexturesSynced = false;
            if (!m_ComputeEncoder)
                m_Context.error("[metal3-trace] failed to create compute command encoder");
        }
        return m_ComputeEncoder;
    }

    id<MTLBlitCommandEncoder> CommandList::getOrCreateBlitEncoder()
    {
        if (m_BlitEncoder)
            return m_BlitEncoder;
        endEncoding();
        @autoreleasepool
        {
            if (!m_ActiveTimerQuery)
            {
                m_BlitEncoder = [trackedCmdBuffer blitCommandEncoder];
            }
            else
            {
                MTLBlitPassDescriptor* desc = [MTLBlitPassDescriptor blitPassDescriptor];
                attachTimerQuery(desc);
                m_BlitEncoder = [trackedCmdBuffer blitCommandEncoderWithDescriptor:desc];
            }
        }
        return m_BlitEncoder;
    }

    void CommandList::attachTimerQuery(MTLRenderPassDescriptor* desc)
    {
        TimerQuery* timer = m_ActiveTimerQuery;
        if (!desc || !timer || !timer->hasSamples || timer->attached)
            return;

        MTLRenderPassSampleBufferAttachmentDescriptor* sample =
            [desc.sampleBufferAttachments objectAtIndexedSubscript:0];
        sample.sampleBuffer = timer->sampleBuffer;
        sample.startOfVertexSampleIndex = timer->sampleStart;
        sample.endOfVertexSampleIndex = MTLCounterDontSample;
        sample.startOfFragmentSampleIndex = MTLCounterDontSample;
        sample.endOfFragmentSampleIndex = timer->sampleStart + 1;
        timer->attached = true;
    }

    void CommandList::attachTimerQuery(MTLComputePassDescriptor* desc)
    {
        TimerQuery* timer = m_ActiveTimerQuery;
        if (!desc || !timer || !timer->hasSamples || timer->attached)
            return;

        MTLComputePassSampleBufferAttachmentDescriptor* sample =
            [desc.sampleBufferAttachments objectAtIndexedSubscript:0];
        sample.sampleBuffer = timer->sampleBuffer;
        sample.startOfEncoderSampleIndex = timer->sampleStart;
        sample.endOfEncoderSampleIndex = timer->sampleStart + 1;
        timer->attached = true;
    }

    void CommandList::attachTimerQuery(MTLBlitPassDescriptor* desc)
    {
        TimerQuery* timer = m_ActiveTimerQuery;
        if (!desc || !timer || !timer->hasSamples || timer->attached)
            return;

        MTLBlitPassSampleBufferAttachmentDescriptor* sample =
            [desc.sampleBufferAttachments objectAtIndexedSubscript:0];
        sample.sampleBuffer = timer->sampleBuffer;
        sample.startOfEncoderSampleIndex = timer->sampleStart;
        sample.endOfEncoderSampleIndex = timer->sampleStart + 1;
        timer->attached = true;
    }

    void CommandList::draw(const DrawArguments& args)
    {
        id<MTLRenderCommandEncoder> encoder = ensureRenderEncoderAndApplyState();
        auto* pipeline = static_cast<GraphicsPipeline*>(m_CurrentGraphicsState.pipeline);
        if (!encoder || !pipeline)
        {
            if (traceMetalRuntime())
                m_Context.warning("[metal3-trace] draw skipped: encoder/pipeline missing");
            return;
        }
        if (pipeline->usesGeometryEmulation)
        {
            if (!m_GeometryEmulationDrawStateValid)
            {
                if (traceMetalRuntime())
                    m_Context.warning("[metal3-trace] draw skipped: geometry-emulation state was not fully bound");
                return;
            }

            IRRuntimeGeometryPipelineConfig config{};
            config.gsVertexSizeInBytes = pipeline->geometryVertexSizeInBytes;
            config.gsMaxInputPrimitivesPerMeshThreadgroup =
                pipeline->geometryMaxInputPrimitivesPerMeshThreadgroup;

            IRRuntimeDrawPrimitivesGeometryEmulation(encoder,
                convertRuntimePrimitiveType(pipeline->desc.primType),
                config,
                args.instanceCount,
                args.vertexCount,
                args.startVertexLocation,
                args.startInstanceLocation);
            return;
        }

        IRRuntimeDrawPrimitives(encoder, pipeline->primitiveType, args.startVertexLocation, args.vertexCount, args.instanceCount, args.startInstanceLocation);
    }

    void CommandList::drawIndexed(const DrawArguments& args)
    {
        id<MTLRenderCommandEncoder> encoder = ensureRenderEncoderAndApplyState();
        auto* pipeline = static_cast<GraphicsPipeline*>(m_CurrentGraphicsState.pipeline);
        auto* indexBuffer = static_cast<Buffer*>(m_CurrentGraphicsState.indexBuffer.buffer);
        if (!encoder || !pipeline || !indexBuffer)
        {
            if (traceMetalRuntime())
                m_Context.warning("[metal3-trace] drawIndexed skipped: encoder/pipeline/index missing");
            return;
        }
        if (pipeline->usesGeometryEmulation)
        {
            if (!m_GeometryEmulationDrawStateValid)
            {
                if (traceMetalRuntime())
                    m_Context.warning("[metal3-trace] drawIndexed skipped: geometry-emulation state was not fully bound");
                return;
            }
            if (!indexBuffer->buffer)
                return;

            IRRuntimeGeometryPipelineConfig config{};
            config.gsVertexSizeInBytes = pipeline->geometryVertexSizeInBytes;
            config.gsMaxInputPrimitivesPerMeshThreadgroup =
                pipeline->geometryMaxInputPrimitivesPerMeshThreadgroup;

            const uint32_t indexSize = m_CurrentGraphicsState.indexBuffer.format == Format::R32_UINT ? 4u : 2u;
            if (m_CurrentGraphicsState.indexBuffer.offset % indexSize != 0 && traceMetalRuntime())
                m_Context.warning("[metal3-trace] geometry-emulation indexed draw has an unaligned index buffer offset");

            const uint32_t startIndex =
                uint32_t(m_CurrentGraphicsState.indexBuffer.offset / indexSize) + args.startIndexLocation;
            if (@available(macOS 13.0, *))
            {
                [encoder useResource:indexBuffer->buffer
                                usage:MTLResourceUsageRead
                               stages:MTLRenderStageObject | MTLRenderStageMesh];
            }

            IRRuntimeDrawIndexedPrimitivesGeometryEmulation(encoder,
                convertRuntimePrimitiveType(pipeline->desc.primType),
                convertIndexFormat(m_CurrentGraphicsState.indexBuffer.format),
                indexBuffer->buffer,
                config,
                args.instanceCount,
                args.vertexCount,
                startIndex,
                args.startVertexLocation,
                args.startInstanceLocation);
            return;
        }

        IRRuntimeDrawIndexedPrimitives(encoder, pipeline->primitiveType, args.vertexCount, convertIndexFormat(m_CurrentGraphicsState.indexBuffer.format), indexBuffer->buffer, m_CurrentGraphicsState.indexBuffer.offset + args.startIndexLocation * (m_CurrentGraphicsState.indexBuffer.format == Format::R32_UINT ? 4 : 2), args.instanceCount, args.startVertexLocation, args.startInstanceLocation);
    }

    void CommandList::drawIndirect(uint32_t offsetBytes, uint32_t drawCount)
    {
        if (!m_CurrentGraphicsStateValid)
        {
            if (traceMetalRuntime())
                m_Context.warning("[metal3-trace] drawIndirect skipped: graphics state invalid");
            return;
        }
        auto* pipeline = static_cast<GraphicsPipeline*>(m_CurrentGraphicsState.pipeline);
        auto* indirectParams = static_cast<Buffer*>(m_CurrentGraphicsState.indirectParams);
        if (!pipeline || !indirectParams || !indirectParams->buffer)
        {
            if (traceMetalRuntime())
                m_Context.warning("[metal3-trace] drawIndirect skipped: pipeline=" + std::string(pipeline ? "yes" : "no") +
                    " indirect='" + (indirectParams ? indirectParams->desc.debugName : std::string("<null>")) + "'");
            return;
        }

        if (pipeline->usesGeometryEmulation)
        {
            flushPendingIndirectDraws();
            drawIndirectGeometryEmulation(offsetBytes, drawCount);
            return;
        }

        id<MTLRenderCommandEncoder> encoder = ensureRenderEncoderAndApplyState();
        if (!encoder)
            return;

        for (uint32_t drawIndex = 0; drawIndex < drawCount; ++drawIndex)
        {
            IRRuntimeDrawPrimitives(encoder, pipeline->primitiveType, indirectParams->buffer, offsetBytes);
            offsetBytes += sizeof(DrawIndirectArguments);
        }
    }

    void CommandList::drawIndirectGeometryEmulation(uint32_t offsetBytes, uint32_t drawCount)
    {
        if (drawCount == 0)
            return;

        auto* pipeline = static_cast<GraphicsPipeline*>(m_CurrentGraphicsState.pipeline);
        auto* indirectParams = static_cast<Buffer*>(m_CurrentGraphicsState.indirectParams);
        if (!pipeline || !indirectParams || !indirectParams->buffer)
            return;

        const uint64_t requiredBytes = uint64_t(offsetBytes) + uint64_t(drawCount) * sizeof(DrawIndirectArguments);
        if (requiredBytes > indirectParams->desc.byteSize)
        {
            m_Context.warning("[metal3-trace] geometry-emulation drawIndirect range exceeds args buffer: required=" +
                std::to_string(requiredBytes) + " bufferSize=" + std::to_string(indirectParams->desc.byteSize) +
                " args='" + indirectParams->desc.debugName + "'");
            return;
        }

        if (@available(macOS 13.0, *))
        {
            const GeometryIndirectFillState& fillState = getGeometryIndirectFillState(m_Context);
            if (!fillState.pipeline)
            {
                m_Context.warning("[metal3] geometry-emulation drawIndirect skipped because the helper pipeline is unavailable");
                return;
            }

            const NSUInteger drawInfoStride = sizeof(IRRuntimeDrawInfo);
            const NSUInteger drawParamsStride = sizeof(IRRuntimeDrawParams);
            const NSUInteger meshArgsStride = sizeof(MTLDispatchThreadgroupsIndirectArguments);
            const NSUInteger drawInfoSize = drawInfoStride * NSUInteger(drawCount);
            const NSUInteger drawParamsSize = drawParamsStride * NSUInteger(drawCount);
            const NSUInteger meshArgsSize = meshArgsStride * NSUInteger(drawCount);

            // The helper compute pass expands each NVRHI DrawIndirectArguments
            // record into the three buffers consumed by IRRuntime GS emulation:
            // draw info, draw params, and Metal mesh indirect dispatch args.
            // These are distinct slices for this call. They share native pages
            // with other calls only at non-overlapping offsets.
            const TransientBufferAllocation drawInfoAllocation = m_TransientIndirectResources.allocatePrivate(drawInfoSize);
            const TransientBufferAllocation drawParams = m_TransientIndirectResources.allocatePrivate(drawParamsSize);
            const TransientBufferAllocation meshIndirectArgs = m_TransientIndirectResources.allocatePrivate(meshArgsSize);
            const TransientBufferAllocation paramsAllocation =
                m_TransientIndirectResources.allocateShared(sizeof(GeometryIndirectParams));
            if (!drawInfoAllocation.buffer || !drawParams.buffer || !meshIndirectArgs.buffer ||
                !paramsAllocation.buffer || !paramsAllocation.cpuAddress)
            {
                m_Context.error("[metal3] failed to allocate geometry-emulation drawIndirect resources");
                return;
            }

            auto* params = static_cast<GeometryIndirectParams*>(paramsAllocation.cpuAddress);
            // Non-indexed draws do not need index-buffer metadata; the helper
            // only reads vertexCount/instance/start values from indirectParams.
            params->drawCount = drawCount;
            params->paramOffsetBytes = offsetBytes;
            params->primitiveType = uint32_t(convertRuntimePrimitiveType(pipeline->desc.primType));
            params->gsVertexSizeInBytes = pipeline->geometryVertexSizeInBytes;
            params->gsMaxInputPrimitivesPerMeshThreadgroup =
                pipeline->geometryMaxInputPrimitivesPerMeshThreadgroup;
            params->gsInstanceCount = pipeline->geometryInstanceCount;
            params->indexed = 0;
            params->indexType = 0;
            params->indexBufferOffsetInElements = 0;
            params->indexBufferAddress = 0;

            m_ReferencedNativeBuffers.push_back(drawInfoAllocation.buffer);
            m_ReferencedNativeBuffers.push_back(drawParams.buffer);
            m_ReferencedNativeBuffers.push_back(meshIndirectArgs.buffer);
            m_ReferencedNativeBuffers.push_back(paramsAllocation.buffer);

            // Leave the render pass, run the compute expansion, then restore the
            // geometry-emulation graphics state before issuing mesh indirect draws.
            endEncoding();
            id<MTLComputeCommandEncoder> compute = getOrCreateComputeEncoder();
            [compute setComputePipelineState:fillState.pipeline];
            [compute setBuffer:indirectParams->buffer offset:0 atIndex:0];
            [compute setBuffer:drawInfoAllocation.buffer offset:drawInfoAllocation.offset atIndex:1];
            [compute setBuffer:drawParams.buffer offset:drawParams.offset atIndex:2];
            [compute setBuffer:meshIndirectArgs.buffer offset:meshIndirectArgs.offset atIndex:3];
            [compute setBuffer:paramsAllocation.buffer offset:paramsAllocation.offset atIndex:4];
            [compute useResource:indirectParams->buffer usage:MTLResourceUsageRead];
            [compute useResource:drawInfoAllocation.buffer usage:MTLResourceUsageWrite];
            [compute useResource:drawParams.buffer usage:MTLResourceUsageWrite];
            [compute useResource:meshIndirectArgs.buffer usage:MTLResourceUsageWrite];

            const NSUInteger threads = std::max<NSUInteger>(1, fillState.pipeline.threadExecutionWidth);
            const NSUInteger groups = (NSUInteger(drawCount) + threads - 1) / threads;
            [compute dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            endEncoding();

            id<MTLRenderCommandEncoder> renderEncoder = getOrCreateRenderEncoder();
            if (!renderEncoder)
                return;

            applyGraphicsStateToEncoder(renderEncoder, m_CurrentGraphicsState);
            m_GraphicsStateDirty = false;
            if (!m_GeometryEmulationDrawStateValid)
            {
                if (traceMetalRuntime())
                    m_Context.warning("[metal3-trace] drawIndirect skipped: geometry-emulation state restore failed");
                return;
            }

            IRRuntimeGeometryPipelineConfig config{};
            config.gsVertexSizeInBytes = pipeline->geometryVertexSizeInBytes;
            config.gsMaxInputPrimitivesPerMeshThreadgroup =
                pipeline->geometryMaxInputPrimitivesPerMeshThreadgroup;
            IRRuntimeDrawInfo drawInfo = IRRuntimeCalculateDrawInfoForGSEmulation(
                convertRuntimePrimitiveType(pipeline->desc.primType),
                (MTLIndexType)-1,
                config.gsVertexSizeInBytes,
                config.gsMaxInputPrimitivesPerMeshThreadgroup,
                1);
            drawInfo.indexType = kIRNonIndexedDraw;

            uint32_t objectThreadgroupSize = 1;
            uint32_t meshThreadgroupSize = 1;
            IRRuntimeCalculateThreadgroupSizeForGeometry(
                convertRuntimePrimitiveType(pipeline->desc.primType),
                config.gsMaxInputPrimitivesPerMeshThreadgroup,
                drawInfo.objectThreadgroupVertexStride,
                &objectThreadgroupSize,
                &meshThreadgroupSize);

            [renderEncoder useResource:drawInfoAllocation.buffer
                                  usage:MTLResourceUsageRead
                                 stages:MTLRenderStageObject | MTLRenderStageMesh];
            [renderEncoder useResource:drawParams.buffer
                                  usage:MTLResourceUsageRead
                                 stages:MTLRenderStageObject | MTLRenderStageMesh];
            [renderEncoder useResource:meshIndirectArgs.buffer
                                  usage:MTLResourceUsageRead
                                 stages:MTLRenderStageObject | MTLRenderStageMesh];

            // Each NVRHI indirect draw became one Metal mesh indirect dispatch.
            // Bind that draw's IRRuntime records and execute the GPU-written
            // threadgroup dimensions.
            for (uint32_t drawIndex = 0; drawIndex < drawCount; ++drawIndex)
            {
                [renderEncoder setObjectBuffer:drawInfoAllocation.buffer
                                        offset:drawInfoAllocation.offset + drawInfoStride * NSUInteger(drawIndex)
                                       atIndex:kIRArgumentBufferUniformsBindPoint];
                [renderEncoder setMeshBuffer:drawInfoAllocation.buffer
                                      offset:drawInfoAllocation.offset + drawInfoStride * NSUInteger(drawIndex)
                                     atIndex:kIRArgumentBufferUniformsBindPoint];
                [renderEncoder setObjectBuffer:drawParams.buffer
                                        offset:drawParams.offset + drawParamsStride * NSUInteger(drawIndex)
                                       atIndex:kIRArgumentBufferDrawArgumentsBindPoint];
                [renderEncoder setMeshBuffer:drawParams.buffer
                                      offset:drawParams.offset + drawParamsStride * NSUInteger(drawIndex)
                                     atIndex:kIRArgumentBufferDrawArgumentsBindPoint];

                [renderEncoder drawMeshThreadgroupsWithIndirectBuffer:meshIndirectArgs.buffer
                                                 indirectBufferOffset:meshIndirectArgs.offset + meshArgsStride * NSUInteger(drawIndex)
                                          threadsPerObjectThreadgroup:MTLSizeMake(objectThreadgroupSize, 1, 1)
                                            threadsPerMeshThreadgroup:MTLSizeMake(meshThreadgroupSize, 1, 1)];
            }
        }
        else if (traceMetalRuntime())
        {
            m_Context.warning("[metal3-trace] geometry-emulation drawIndirect requires mesh draw support");
        }
    }
    
    void CommandList::drawIndexedIndirect(uint32_t offsetBytes, uint32_t drawCount)
    {
        if (!m_CurrentGraphicsStateValid)
        {
            if (traceMetalRuntime())
                m_Context.warning("[metal3-trace] drawIndexedIndirect skipped: graphics state invalid");
            return;
        }
        auto* pipeline = static_cast<GraphicsPipeline*>(m_CurrentGraphicsState.pipeline);
        auto* indexBuffer = static_cast<Buffer*>(m_CurrentGraphicsState.indexBuffer.buffer);
        auto* indirectParams = static_cast<Buffer*>(m_CurrentGraphicsState.indirectParams);
        if (!pipeline || !indexBuffer || !indexBuffer->buffer || !indirectParams || !indirectParams->buffer)
        {
            if (traceMetalRuntime())
                m_Context.warning("[metal3-trace] drawIndexedIndirect skipped: pipeline=" + std::string(pipeline ? "yes" : "no") +
                    " index='" + (indexBuffer ? indexBuffer->desc.debugName : std::string("<null>")) +
                    "' indirect='" + (indirectParams ? indirectParams->desc.debugName : std::string("<null>")) + "'");
            return;
        }

        const uint64_t requiredBytes = uint64_t(offsetBytes) + uint64_t(drawCount) * sizeof(DrawIndexedIndirectArguments);
        if (requiredBytes > indirectParams->desc.byteSize)
            m_Context.warning("[metal3-trace] drawIndexedIndirect range exceeds args buffer: required=" +
                std::to_string(requiredBytes) + " bufferSize=" + std::to_string(indirectParams->desc.byteSize) +
                " args='" + indirectParams->desc.debugName + "'");

        static int drawIndexedIndirectLogCount = 0;
        if (traceMetalRuntime() && drawIndexedIndirectLogCount++ < 96)
            m_Context.info("[metal3-trace] drawIndexedIndirect count=" + std::to_string(drawCount) +
                " offset=" + std::to_string(offsetBytes) +
                " index='" + indexBuffer->desc.debugName +
                "' args='" + indirectParams->desc.debugName + "'");

        if (pipeline->usesGeometryEmulation)
        {
            flushPendingIndirectDraws();
            drawIndexedIndirectGeometryEmulation(offsetBytes, drawCount);
            return;
        }

        id<MTLRenderCommandEncoder> encoder = ensureRenderEncoderAndApplyState();
        if (!encoder)
            return;

        for (uint32_t drawIndex = 0; drawIndex < drawCount; ++drawIndex)
        {
            // Keep converted vertex shaders in the same draw-parameter path as
            // direct indexed draws. This is especially important for indirect
            // base-instance/start-instance data produced by GPU culling.
            IRRuntimeDrawIndexedPrimitives(encoder,
                pipeline->primitiveType,
                convertIndexFormat(m_CurrentGraphicsState.indexBuffer.format),
                indexBuffer->buffer,
                m_CurrentGraphicsState.indexBuffer.offset,
                indirectParams->buffer,
                offsetBytes);
            offsetBytes += sizeof(DrawIndexedIndirectArguments);
        }
    }

    void CommandList::drawIndexedIndirectGeometryEmulation(uint32_t offsetBytes, uint32_t drawCount)
    {
        if (drawCount == 0)
            return;

        auto* pipeline = static_cast<GraphicsPipeline*>(m_CurrentGraphicsState.pipeline);
        auto* indexBuffer = static_cast<Buffer*>(m_CurrentGraphicsState.indexBuffer.buffer);
        auto* indirectParams = static_cast<Buffer*>(m_CurrentGraphicsState.indirectParams);
        if (!pipeline || !indexBuffer || !indexBuffer->buffer || !indirectParams || !indirectParams->buffer)
            return;

        const uint64_t requiredBytes = uint64_t(offsetBytes) + uint64_t(drawCount) * sizeof(DrawIndexedIndirectArguments);
        if (requiredBytes > indirectParams->desc.byteSize)
        {
            m_Context.warning("[metal3-trace] geometry-emulation drawIndexedIndirect range exceeds args buffer: required=" +
                std::to_string(requiredBytes) + " bufferSize=" + std::to_string(indirectParams->desc.byteSize) +
                " args='" + indirectParams->desc.debugName + "'");
            return;
        }

        const uint32_t indexSize = m_CurrentGraphicsState.indexBuffer.format == Format::R32_UINT ? 4u : 2u;
        if (m_CurrentGraphicsState.indexBuffer.offset % indexSize != 0 && traceMetalRuntime())
            m_Context.warning("[metal3-trace] geometry-emulation indexed indirect draw has an unaligned index buffer offset");

        if (@available(macOS 13.0, *))
        {
            const GeometryIndirectFillState& fillState = getGeometryIndirectFillState(m_Context);
            if (!fillState.pipeline)
            {
                m_Context.warning("[metal3] geometry-emulation drawIndexedIndirect skipped because the helper pipeline is unavailable");
                return;
            }

            const NSUInteger drawInfoStride = sizeof(IRRuntimeDrawInfo);
            const NSUInteger drawParamsStride = sizeof(IRRuntimeDrawParams);
            const NSUInteger meshArgsStride = sizeof(MTLDispatchThreadgroupsIndirectArguments);
            const NSUInteger drawInfoSize = drawInfoStride * NSUInteger(drawCount);
            const NSUInteger drawParamsSize = drawParamsStride * NSUInteger(drawCount);
            const NSUInteger meshArgsSize = meshArgsStride * NSUInteger(drawCount);

            const TransientBufferAllocation drawInfoAllocation = m_TransientIndirectResources.allocatePrivate(drawInfoSize);
            const TransientBufferAllocation drawParams = m_TransientIndirectResources.allocatePrivate(drawParamsSize);
            const TransientBufferAllocation meshIndirectArgs = m_TransientIndirectResources.allocatePrivate(meshArgsSize);
            const TransientBufferAllocation paramsAllocation =
                m_TransientIndirectResources.allocateShared(sizeof(GeometryIndirectParams));
            if (!drawInfoAllocation.buffer || !drawParams.buffer || !meshIndirectArgs.buffer ||
                !paramsAllocation.buffer || !paramsAllocation.cpuAddress)
            {
                m_Context.error("[metal3] failed to allocate geometry-emulation drawIndexedIndirect resources");
                return;
            }

            auto* params = static_cast<GeometryIndirectParams*>(paramsAllocation.cpuAddress);
            params->drawCount = drawCount;
            params->paramOffsetBytes = offsetBytes;
            params->primitiveType = uint32_t(convertRuntimePrimitiveType(pipeline->desc.primType));
            params->gsVertexSizeInBytes = pipeline->geometryVertexSizeInBytes;
            params->gsMaxInputPrimitivesPerMeshThreadgroup =
                pipeline->geometryMaxInputPrimitivesPerMeshThreadgroup;
            params->gsInstanceCount = pipeline->geometryInstanceCount;
            params->indexed = 1;
            params->indexType = uint32_t(convertIndexFormat(m_CurrentGraphicsState.indexBuffer.format));
            params->indexBufferOffsetInElements =
                uint32_t(m_CurrentGraphicsState.indexBuffer.offset / indexSize);
            params->indexBufferAddress = indexBuffer->getGpuVirtualAddress();

            endEncoding();
            id<MTLComputeCommandEncoder> compute = getOrCreateComputeEncoder();
            [compute setComputePipelineState:fillState.pipeline];
            [compute setBuffer:indirectParams->buffer offset:0 atIndex:0];
            [compute setBuffer:drawInfoAllocation.buffer offset:drawInfoAllocation.offset atIndex:1];
            [compute setBuffer:drawParams.buffer offset:drawParams.offset atIndex:2];
            [compute setBuffer:meshIndirectArgs.buffer offset:meshIndirectArgs.offset atIndex:3];
            [compute setBuffer:paramsAllocation.buffer offset:paramsAllocation.offset atIndex:4];
            [compute useResource:indirectParams->buffer usage:MTLResourceUsageRead];
            [compute useResource:drawInfoAllocation.buffer usage:MTLResourceUsageWrite];
            [compute useResource:drawParams.buffer usage:MTLResourceUsageWrite];
            [compute useResource:meshIndirectArgs.buffer usage:MTLResourceUsageWrite];

            const NSUInteger threads = std::max<NSUInteger>(1, fillState.pipeline.threadExecutionWidth);
            const NSUInteger groups = (NSUInteger(drawCount) + threads - 1) / threads;
            [compute dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            endEncoding();

            id<MTLRenderCommandEncoder> renderEncoder = getOrCreateRenderEncoder();
            if (!renderEncoder)
                return;

            applyGraphicsStateToEncoder(renderEncoder, m_CurrentGraphicsState);
            m_GraphicsStateDirty = false;
            if (!m_GeometryEmulationDrawStateValid)
            {
                if (traceMetalRuntime())
                    m_Context.warning("[metal3-trace] drawIndexedIndirect skipped: geometry-emulation state restore failed");
                return;
            }

            IRRuntimeGeometryPipelineConfig config{};
            config.gsVertexSizeInBytes = pipeline->geometryVertexSizeInBytes;
            config.gsMaxInputPrimitivesPerMeshThreadgroup =
                pipeline->geometryMaxInputPrimitivesPerMeshThreadgroup;
            IRRuntimeDrawInfo drawInfo = IRRuntimeCalculateDrawInfoForGSEmulation(
                convertRuntimePrimitiveType(pipeline->desc.primType),
                convertIndexFormat(m_CurrentGraphicsState.indexBuffer.format),
                config.gsVertexSizeInBytes,
                config.gsMaxInputPrimitivesPerMeshThreadgroup,
                1);

            uint32_t objectThreadgroupSize = 1;
            uint32_t meshThreadgroupSize = 1;
            IRRuntimeCalculateThreadgroupSizeForGeometry(
                convertRuntimePrimitiveType(pipeline->desc.primType),
                config.gsMaxInputPrimitivesPerMeshThreadgroup,
                drawInfo.objectThreadgroupVertexStride,
                &objectThreadgroupSize,
                &meshThreadgroupSize);

            [renderEncoder useResource:indexBuffer->buffer
                                  usage:MTLResourceUsageRead
                                 stages:MTLRenderStageObject | MTLRenderStageMesh];
            [renderEncoder useResource:drawInfoAllocation.buffer
                                  usage:MTLResourceUsageRead
                                 stages:MTLRenderStageObject | MTLRenderStageMesh];
            [renderEncoder useResource:drawParams.buffer
                                  usage:MTLResourceUsageRead
                                 stages:MTLRenderStageObject | MTLRenderStageMesh];
            [renderEncoder useResource:meshIndirectArgs.buffer
                                  usage:MTLResourceUsageRead
                                 stages:MTLRenderStageObject | MTLRenderStageMesh];

            for (uint32_t drawIndex = 0; drawIndex < drawCount; ++drawIndex)
            {
                [renderEncoder setObjectBuffer:drawInfoAllocation.buffer
                                        offset:drawInfoAllocation.offset + drawInfoStride * NSUInteger(drawIndex)
                                       atIndex:kIRArgumentBufferUniformsBindPoint];
                [renderEncoder setMeshBuffer:drawInfoAllocation.buffer
                                      offset:drawInfoAllocation.offset + drawInfoStride * NSUInteger(drawIndex)
                                     atIndex:kIRArgumentBufferUniformsBindPoint];
                [renderEncoder setObjectBuffer:drawParams.buffer
                                        offset:drawParams.offset + drawParamsStride * NSUInteger(drawIndex)
                                       atIndex:kIRArgumentBufferDrawArgumentsBindPoint];
                [renderEncoder setMeshBuffer:drawParams.buffer
                                      offset:drawParams.offset + drawParamsStride * NSUInteger(drawIndex)
                                     atIndex:kIRArgumentBufferDrawArgumentsBindPoint];

                [renderEncoder drawMeshThreadgroupsWithIndirectBuffer:meshIndirectArgs.buffer
                                                 indirectBufferOffset:meshIndirectArgs.offset + meshArgsStride * NSUInteger(drawIndex)
                                          threadsPerObjectThreadgroup:MTLSizeMake(objectThreadgroupSize, 1, 1)
                                            threadsPerMeshThreadgroup:MTLSizeMake(meshThreadgroupSize, 1, 1)];
            }
        }
        else if (traceMetalRuntime())
        {
            m_Context.warning("[metal3-trace] geometry-emulation drawIndexedIndirect requires mesh draw support");
        }
    }

    void CommandList::drawIndexedIndirectCount(uint32_t paramOffsetBytes, uint32_t countOffsetBytes, uint32_t maxDrawCount)
    {
        if (!m_CurrentGraphicsStateValid || maxDrawCount == 0)
            return;

        auto* framebuffer = static_cast<Framebuffer*>(m_CurrentGraphicsState.framebuffer);
        auto* pipeline = static_cast<GraphicsPipeline*>(m_CurrentGraphicsState.pipeline);
        auto* indexBuffer = static_cast<Buffer*>(m_CurrentGraphicsState.indexBuffer.buffer);
        auto* indirectParams = static_cast<Buffer*>(m_CurrentGraphicsState.indirectParams);
        auto* indirectCount = static_cast<Buffer*>(m_CurrentGraphicsState.indirectCountBuffer);
        if (!framebuffer || !pipeline || !indexBuffer || !indexBuffer->buffer ||
            !indirectParams || !indirectParams->buffer || !indirectCount || !indirectCount->buffer)
        {
            if (traceMetalRuntime())
                m_Context.warning("[metal3-trace] drawIndexedIndirectCount skipped: missing framebuffer/pipeline/index/args/count buffer");
            return;
        }

        // If switching framebuffers from an earlier queued batch, flush the earlier batch first.
        if (m_PendingIndirectFramebuffer && m_PendingIndirectFramebuffer != framebuffer)
            flushPendingIndirectDraws();

        // If a render pass is currently open (e.g. a regular draw ran earlier on the
        // same pass), close it before accumulating ICB fills so compute fills run
        // cleanly before the new render pass executes the ICB commands.
        if (m_RenderEncoder)
            endEncoding();

        m_PendingIndirectFramebuffer = framebuffer;
        m_PendingIndirectDraws.push_back(PendingCountedIndirectDraw{
            m_CurrentGraphicsState,
            paramOffsetBytes,
            countOffsetBytes,
            maxDrawCount
        });
    }

    void CommandList::flushPendingIndirectDraws()
    {
        if (m_PendingIndirectDraws.empty())
            return;

        std::vector<PendingCountedIndirectDraw> batch = std::move(m_PendingIndirectDraws);
        m_PendingIndirectDraws.clear();
        Framebuffer* batchFramebuffer = m_PendingIndirectFramebuffer;
        m_PendingIndirectFramebuffer = nullptr;

        if (!batchFramebuffer)
            return;

        struct PreparedIndirectDraw
        {
            const PendingCountedIndirectDraw* source = nullptr;
            bool isGeometryEmulation = false;
            id<MTLComputePipelineState> computePipeline = nil;
            id<MTLIndirectCommandBuffer> icb = nil;
            TransientBufferAllocation executionRange{};
            TransientBufferAllocation paramsAllocation{};
            TransientBufferAllocation icbArgumentBuffer{};
            TransientBufferAllocation drawInfo{};
            TransientBufferAllocation drawParams{};
            id<MTLBuffer> vertexBufferTable = nil;
            NSUInteger vertexBufferTableOffset = 0;
            ArgumentTableAllocation objectArgumentTable{};
            ArgumentTableAllocation meshArgumentTable{};
            ArgumentTableAllocation fragmentArgumentTable{};
            id<MTLBuffer> indirectParamsBuffer = nil;
            id<MTLBuffer> indirectCountBuffer = nil;
            id<MTLBuffer> indexBuffer = nil;
        };

        @autoreleasepool
        {
            std::vector<PreparedIndirectDraw> prepared;
            prepared.reserve(batch.size());

            MTLIndirectCommandBufferDescriptor* standardIcbDesc = nil;
            MTLIndirectCommandBufferDescriptor* geometryIcbDesc = nil;

            for (const PendingCountedIndirectDraw& item : batch)
            {
                auto* pipeline = static_cast<GraphicsPipeline*>(item.state.pipeline);
                auto* indexBuffer = static_cast<Buffer*>(item.state.indexBuffer.buffer);
                auto* indirectParams = static_cast<Buffer*>(item.state.indirectParams);
                auto* indirectCount = static_cast<Buffer*>(item.state.indirectCountBuffer);
                if (!pipeline || !indexBuffer || !indexBuffer->buffer ||
                    !indirectParams || !indirectParams->buffer ||
                    !indirectCount || !indirectCount->buffer)
                    continue;

                if (pipeline->usesGeometryEmulation)
                {
                    if (@available(macOS 14.0, *))
                    {
                        if (pipeline->geometryVertexSizeInBytes == 0 ||
                            pipeline->geometryMaxInputPrimitivesPerMeshThreadgroup == 0)
                            continue;

                        const uint64_t requiredParamBytes =
                            uint64_t(item.paramOffsetBytes) + uint64_t(item.maxDrawCount) * sizeof(DrawIndexedIndirectArguments);
                        const uint64_t requiredCountBytes = uint64_t(item.countOffsetBytes) + sizeof(uint32_t);
                        if (requiredParamBytes > indirectParams->desc.byteSize ||
                            requiredCountBytes > indirectCount->desc.byteSize)
                            continue;

                        const uint32_t indexSize = item.state.indexBuffer.format == Format::R32_UINT ? 4u : 2u;
                        if (item.state.indexBuffer.offset % indexSize != 0)
                            continue;

                        const GeometryIndexedIndirectCountIcbFillState& fillState =
                            getGeometryIndexedIndirectCountIcbFillState(m_Context);
                        if (!fillState.pipeline || !fillState.icbEncoder)
                            continue;

                        id<MTLBuffer> vertexBufferTable = nil;
                        NSUInteger vertexBufferTableOffset = 0;
                        if (!prepareGeometryEmulationVertexBuffers(*pipeline, item.state, vertexBufferTable, vertexBufferTableOffset))
                            continue;

                        const ArgumentTableAllocation objectArgTable = getOrCreateArgumentTable(pipeline->objectBindingPlan, item.state.bindings);
                        const ArgumentTableAllocation meshArgTable = getOrCreateArgumentTable(pipeline->meshBindingPlan, item.state.bindings);
                        const ArgumentTableAllocation fragmentArgTable = pipeline->desc.PS
                            ? getOrCreateArgumentTable(pipeline->fragmentBindingPlan, item.state.bindings)
                            : ArgumentTableAllocation{};
                        if (!vertexBufferTable ||
                            (pipeline->objectBindingPlan.resourceCount != 0 && !objectArgTable.buffer) ||
                            (pipeline->meshBindingPlan.resourceCount != 0 && !meshArgTable.buffer) ||
                            (pipeline->fragmentBindingPlan.resourceCount != 0 && !fragmentArgTable.buffer))
                            continue;

                        if (!geometryIcbDesc)
                        {
                            geometryIcbDesc = [[MTLIndirectCommandBufferDescriptor alloc] init];
                            geometryIcbDesc.commandTypes = MTLIndirectCommandTypeDrawMeshThreadgroups;
                            geometryIcbDesc.inheritPipelineState = YES;
                            geometryIcbDesc.inheritBuffers = NO;
                            geometryIcbDesc.maxObjectBufferBindCount = std::max<NSUInteger>(
                                kIRArgumentBufferUniformsBindPoint + 1,
                                std::max<NSUInteger>(kIRArgumentBufferDrawArgumentsBindPoint + 1,
                                    kIRArgumentBufferBindPoint + 1));
                            geometryIcbDesc.maxMeshBufferBindCount = std::max<NSUInteger>(
                                kIRArgumentBufferUniformsBindPoint + 1,
                                std::max<NSUInteger>(kIRArgumentBufferDrawArgumentsBindPoint + 1,
                                    kIRArgumentBufferBindPoint + 1));
                            geometryIcbDesc.maxFragmentBufferBindCount = kIRArgumentBufferBindPoint + 1;
                        }

                        NSUInteger icbBaseIndex = 0;
                        id<MTLIndirectCommandBuffer> icb =
                            m_TransientIndirectResources.acquireIndirectCommandBufferRange(
                                geometryIcbDesc, NSUInteger(item.maxDrawCount), &icbBaseIndex);
                        const TransientBufferAllocation executionRange =
                            m_TransientIndirectResources.allocatePrivate(sizeof(MTLIndirectCommandBufferExecutionRange));
                        const TransientBufferAllocation drawInfo =
                            m_TransientIndirectResources.allocatePrivate(sizeof(IRRuntimeDrawInfo) * NSUInteger(item.maxDrawCount));
                        const TransientBufferAllocation drawParams =
                            m_TransientIndirectResources.allocatePrivate(sizeof(IRRuntimeDrawParams) * NSUInteger(item.maxDrawCount));
                        const TransientBufferAllocation paramsAllocation =
                            m_TransientIndirectResources.allocateShared(sizeof(GeometryIndexedIndirectCountParams));
                        const TransientBufferAllocation icbArgumentBuffer =
                            m_TransientIndirectResources.allocateShared(fillState.icbEncoder.encodedLength);
                        if (!icb || !executionRange.buffer || !drawInfo.buffer || !drawParams.buffer ||
                            !paramsAllocation.buffer || !paramsAllocation.cpuAddress ||
                            !icbArgumentBuffer.buffer || !icbArgumentBuffer.cpuAddress)
                            continue;

                        [fillState.icbEncoder setArgumentBuffer:icbArgumentBuffer.buffer offset:icbArgumentBuffer.offset];
                        [fillState.icbEncoder setIndirectCommandBuffer:icb atIndex:0];

                        auto* params = reinterpret_cast<GeometryIndexedIndirectCountParams*>(paramsAllocation.cpuAddress);
                        params->maxDrawCount = item.maxDrawCount;
                        params->paramOffsetBytes = item.paramOffsetBytes;
                        params->countOffsetBytes = item.countOffsetBytes;
                        params->primitiveType = uint32_t(convertRuntimePrimitiveType(pipeline->desc.primType));
                        params->gsVertexSizeInBytes = pipeline->geometryVertexSizeInBytes;
                        params->gsMaxInputPrimitivesPerMeshThreadgroup =
                            pipeline->geometryMaxInputPrimitivesPerMeshThreadgroup;
                        params->gsInstanceCount = pipeline->geometryInstanceCount;
                        params->indexType = uint32_t(convertIndexFormat(item.state.indexBuffer.format));
                        params->indexBufferOffsetInElements =
                            uint32_t(item.state.indexBuffer.offset / indexSize);
                        params->indexBufferAddress = indexBuffer->getGpuVirtualAddress();
                        params->hasObjectArgumentTable = objectArgTable.buffer ? 1u : 0u;
                        params->hasMeshArgumentTable = meshArgTable.buffer ? 1u : 0u;
                        params->hasFragmentArgumentTable = fragmentArgTable.buffer ? 1u : 0u;
                        params->icbBaseIndex = uint32_t(icbBaseIndex);
                        params->pad = 0;

                        PreparedIndirectDraw p{};
                        p.source = &item;
                        p.isGeometryEmulation = true;
                        p.computePipeline = fillState.pipeline;
                        p.icb = icb;
                        p.executionRange = executionRange;
                        p.paramsAllocation = paramsAllocation;
                        p.icbArgumentBuffer = icbArgumentBuffer;
                        p.drawInfo = drawInfo;
                        p.drawParams = drawParams;
                        p.vertexBufferTable = vertexBufferTable;
                        p.vertexBufferTableOffset = vertexBufferTableOffset;
                        p.objectArgumentTable = objectArgTable;
                        p.meshArgumentTable = meshArgTable;
                        p.fragmentArgumentTable = fragmentArgTable;
                        p.indirectParamsBuffer = indirectParams->buffer;
                        p.indirectCountBuffer = indirectCount->buffer;
                        p.indexBuffer = indexBuffer->buffer;
                        prepared.push_back(p);
                    }
                }
                else
                {
                    const IndexedIndirectIcbFillState& fillState = getIndexedIndirectIcbFillState(m_Context);
                    if (!fillState.pipeline || !fillState.icbEncoder)
                        continue;

                    if (!standardIcbDesc)
                    {
                        standardIcbDesc = [[MTLIndirectCommandBufferDescriptor alloc] init];
                        standardIcbDesc.commandTypes = MTLIndirectCommandTypeDrawIndexed;
                        standardIcbDesc.inheritPipelineState = YES;
                        standardIcbDesc.inheritBuffers = YES;
                        standardIcbDesc.maxVertexBufferBindCount =
                            std::max<NSUInteger>(c_IrDrawArgumentsBindPoint + 1, c_MscVertexBufferBindPoint + 1);
                        standardIcbDesc.maxFragmentBufferBindCount = 0;
                    }

                    NSUInteger icbBaseIndex = 0;
                    id<MTLIndirectCommandBuffer> icb =
                        m_TransientIndirectResources.acquireIndirectCommandBufferRange(
                            standardIcbDesc, NSUInteger(item.maxDrawCount), &icbBaseIndex);
                    const TransientBufferAllocation executionRange =
                        m_TransientIndirectResources.allocatePrivate(sizeof(MTLIndirectCommandBufferExecutionRange));
                    const TransientBufferAllocation paramsAllocation =
                        m_TransientIndirectResources.allocateShared(sizeof(IcbIndexedIndirectParams));
                    const TransientBufferAllocation icbArgumentBuffer =
                        m_TransientIndirectResources.allocateShared(fillState.icbEncoder.encodedLength);
                    if (!icb || !executionRange.buffer || !paramsAllocation.buffer || !paramsAllocation.cpuAddress ||
                        !icbArgumentBuffer.buffer || !icbArgumentBuffer.cpuAddress)
                        continue;

                    [fillState.icbEncoder setArgumentBuffer:icbArgumentBuffer.buffer offset:icbArgumentBuffer.offset];
                    [fillState.icbEncoder setIndirectCommandBuffer:icb atIndex:0];

                    auto* params = reinterpret_cast<IcbIndexedIndirectParams*>(paramsAllocation.cpuAddress);
                    params->maxDrawCount = item.maxDrawCount;
                    params->paramOffsetBytes = item.paramOffsetBytes;
                    params->countOffsetBytes = item.countOffsetBytes;
                    params->indexType = item.state.indexBuffer.format == Format::R16_UINT ? 0u : 1u;
                    params->indexBufferOffset = uint32_t(item.state.indexBuffer.offset);
                    params->primitiveType = uint32_t(pipeline->primitiveType);
                    params->drawArgumentsBindPoint = c_IrDrawArgumentsBindPoint;
                    params->icbBaseIndex = uint32_t(icbBaseIndex);

                    PreparedIndirectDraw p{};
                    p.source = &item;
                    p.isGeometryEmulation = false;
                    p.computePipeline = fillState.pipeline;
                    p.icb = icb;
                    p.executionRange = executionRange;
                    p.paramsAllocation = paramsAllocation;
                    p.icbArgumentBuffer = icbArgumentBuffer;
                    p.indirectParamsBuffer = indirectParams->buffer;
                    p.indirectCountBuffer = indirectCount->buffer;
                    p.indexBuffer = indexBuffer->buffer;
                    prepared.push_back(p);
                }
            }

            if (prepared.empty())
                return;

            // Pass 2: Execute ALL ICB-fill compute dispatches in a SINGLE compute encoder
            // (and zero resetCommandsInBuffer blit encoders — the kernels call command.reset()).
            id<MTLComputeCommandEncoder> compute = getOrCreateComputeEncoder();
            if (!compute)
                return;

            id<MTLComputePipelineState> boundComputePso = nil;
            for (const PreparedIndirectDraw& p : prepared)
            {
                if (boundComputePso != p.computePipeline)
                {
                    [compute setComputePipelineState:p.computePipeline];
                    boundComputePso = p.computePipeline;
                }

                if (p.isGeometryEmulation)
                {
                    [compute setBuffer:p.indirectParamsBuffer offset:0 atIndex:0];
                    [compute setBuffer:p.indirectCountBuffer offset:0 atIndex:1];
                    [compute setBuffer:p.executionRange.buffer offset:p.executionRange.offset atIndex:2];
                    [compute setBuffer:p.icbArgumentBuffer.buffer offset:p.icbArgumentBuffer.offset atIndex:3];
                    [compute setBuffer:p.drawInfo.buffer offset:p.drawInfo.offset atIndex:4];
                    [compute setBuffer:p.drawParams.buffer offset:p.drawParams.offset atIndex:5];
                    [compute setBuffer:p.paramsAllocation.buffer offset:p.paramsAllocation.offset atIndex:6];
                    [compute setBuffer:p.vertexBufferTable offset:p.vertexBufferTableOffset atIndex:7];
                    [compute setBuffer:(p.objectArgumentTable.buffer ? p.objectArgumentTable.buffer : p.paramsAllocation.buffer)
                                offset:(p.objectArgumentTable.buffer ? p.objectArgumentTable.offset : p.paramsAllocation.offset) atIndex:8];
                    [compute setBuffer:(p.meshArgumentTable.buffer ? p.meshArgumentTable.buffer : p.paramsAllocation.buffer)
                                offset:(p.meshArgumentTable.buffer ? p.meshArgumentTable.offset : p.paramsAllocation.offset) atIndex:9];
                    [compute setBuffer:(p.fragmentArgumentTable.buffer ? p.fragmentArgumentTable.buffer : p.paramsAllocation.buffer)
                                offset:(p.fragmentArgumentTable.buffer ? p.fragmentArgumentTable.offset : p.paramsAllocation.offset) atIndex:10];

                    id<MTLResource> readResources[8];
                    NSUInteger readCount = 0;
                    readResources[readCount++] = p.indirectParamsBuffer;
                    readResources[readCount++] = p.indirectCountBuffer;
                    readResources[readCount++] = p.indexBuffer;
                    readResources[readCount++] = p.icbArgumentBuffer.buffer;
                    readResources[readCount++] = p.vertexBufferTable;
                    if (p.objectArgumentTable.buffer) readResources[readCount++] = p.objectArgumentTable.buffer;
                    if (p.meshArgumentTable.buffer) readResources[readCount++] = p.meshArgumentTable.buffer;
                    if (p.fragmentArgumentTable.buffer) readResources[readCount++] = p.fragmentArgumentTable.buffer;
                    [compute useResources:readResources count:readCount usage:MTLResourceUsageRead];

                    id<MTLResource> writeResources[4] = { p.executionRange.buffer, p.drawInfo.buffer, p.drawParams.buffer, p.icb };
                    [compute useResources:writeResources count:4 usage:MTLResourceUsageWrite];
                }
                else
                {
                    [compute setBuffer:p.indirectParamsBuffer offset:0 atIndex:0];
                    [compute setBuffer:p.indirectCountBuffer offset:0 atIndex:1];
                    [compute setBuffer:p.executionRange.buffer offset:p.executionRange.offset atIndex:2];
                    [compute setBuffer:p.icbArgumentBuffer.buffer offset:p.icbArgumentBuffer.offset atIndex:3];
                    [compute setBuffer:p.indexBuffer offset:0 atIndex:4];
                    [compute setBuffer:p.paramsAllocation.buffer offset:p.paramsAllocation.offset atIndex:5];

                    id<MTLResource> readResources[3] = { p.indirectParamsBuffer, p.indirectCountBuffer, p.indexBuffer };
                    [compute useResources:readResources count:3 usage:MTLResourceUsageRead];
                    id<MTLResource> writeResources[2] = { p.executionRange.buffer, p.icb };
                    [compute useResources:writeResources count:2 usage:MTLResourceUsageWrite];
                }

                const NSUInteger threads = std::max<NSUInteger>(1, p.computePipeline.threadExecutionWidth);
                const NSUInteger groups = (NSUInteger(p.source->maxDrawCount) + threads - 1) / threads;
                [compute dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            }
            endEncoding();

            // Pass 3: Open ONE TBDR render pass for batchFramebuffer and replay all
            // prepared ICB draws with differential graphics state updates.
            IFramebuffer* savedFramebuffer = m_CurrentGraphicsState.framebuffer;
            m_CurrentGraphicsState.framebuffer = batchFramebuffer;
            id<MTLRenderCommandEncoder> renderEncoder = getOrCreateRenderEncoder();
            m_CurrentGraphicsState.framebuffer = savedFramebuffer;
            if (!renderEncoder)
                return;

            for (const PreparedIndirectDraw& p : prepared)
            {
                applyGraphicsStateToEncoder(renderEncoder, p.source->state);

                if (p.isGeometryEmulation)
                {
                    if (@available(macOS 14.0, *))
                    {
                        // Bind the pre-uploaded vertexBufferTable so the mesh pipeline
                        // and ICB reference the exact same table without re-uploading.
                        m_GeometryEmulationVertexBuffers = p.vertexBufferTable;
                        m_GeometryEmulationVertexBuffersOffset = p.vertexBufferTableOffset;
                        m_GeometryEmulationDrawStateValid = true;
                        [renderEncoder setObjectBuffer:p.vertexBufferTable offset:p.vertexBufferTableOffset atIndex:0];

                        id<MTLResource> omResources[5] = {
                            p.icb, p.executionRange.buffer, p.indexBuffer, p.drawInfo.buffer, p.drawParams.buffer
                        };
                        [renderEncoder useResources:omResources
                                              count:5
                                              usage:MTLResourceUsageRead
                                             stages:MTLRenderStageObject | MTLRenderStageMesh];
                        [renderEncoder useResource:p.vertexBufferTable
                                             usage:MTLResourceUsageRead
                                            stages:MTLRenderStageObject];
                        if (p.objectArgumentTable.buffer)
                            [renderEncoder useResource:p.objectArgumentTable.buffer
                                                 usage:MTLResourceUsageRead
                                                stages:MTLRenderStageObject];
                        if (p.meshArgumentTable.buffer)
                            [renderEncoder useResource:p.meshArgumentTable.buffer
                                                 usage:MTLResourceUsageRead
                                                stages:MTLRenderStageMesh];
                        if (p.fragmentArgumentTable.buffer)
                            [renderEncoder useResource:p.fragmentArgumentTable.buffer
                                                 usage:MTLResourceUsageRead
                                                stages:MTLRenderStageFragment];

                        [renderEncoder executeCommandsInBuffer:p.icb
                                                indirectBuffer:p.executionRange.buffer
                                          indirectBufferOffset:p.executionRange.offset];
                    }
                }
                else
                {
                    id<MTLResource> readResources[4] = {
                        p.icb, p.executionRange.buffer, p.indirectParamsBuffer, p.indexBuffer
                    };
                    [renderEncoder useResources:readResources
                                          count:4
                                          usage:MTLResourceUsageRead
                                         stages:MTLRenderStageVertex];
                    [renderEncoder executeCommandsInBuffer:p.icb
                                            indirectBuffer:p.executionRange.buffer
                                      indirectBufferOffset:p.executionRange.offset];
                }
            }

            // Ensure any subsequent regular draw re-checks differential state cleanly.
            m_GraphicsStateDirty = true;
        }
    }

    void CommandList::setComputeState(const ComputeState& state)
    {
        flushPendingIndirectDraws();
        flushPendingClearsForComputeBindings(state.bindings);
        m_CurrentComputeState = state;
        m_CurrentComputeStateValid = true;
        id<MTLComputeCommandEncoder> encoder = getOrCreateComputeEncoder();
        auto* pipeline = static_cast<ComputePipeline*>(state.pipeline);
        if (!encoder || !pipeline)
        {
            if (traceMetalRuntime())
                m_Context.warning("[metal3-trace] setComputeState skipped: encoder=" +
                    std::string(encoder ? "yes" : "no") + " pipeline=" + (pipeline ? "yes" : "no"));
            return;
        }

        [encoder setComputePipelineState:pipeline->pipeline];
        applyComputeBindings(encoder, state);

        const ArgumentTableAllocation allocation = getOrCreateArgumentTable(pipeline->computeBindingPlan, state.bindings);
        if (allocation.buffer)
        {
            [encoder setBuffer:allocation.buffer offset:allocation.offset atIndex:kIRArgumentBufferBindPoint];
            [encoder useResource:allocation.buffer usage:MTLResourceUsageRead];
            useArgumentTableResources(encoder, state.bindings, pipeline->computeBindingPlan);
        }
        else if (traceMetalRuntime() && pipeline->computeBindingPlan.valid && pipeline->computeBindingPlan.resourceCount != 0)
        {
            static int missingComputeArgBufferLogs = 0;
            if (missingComputeArgBufferLogs++ < 16)
                m_Context.warning("[metal3-trace] setComputeState created no cached argument table");
        }
    }

    void CommandList::dispatch(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ)
    {
        flushPendingIndirectDraws();
        if (!m_CurrentComputeStateValid)
        {
            if (traceMetalRuntime())
                m_Context.warning("[metal3-trace] dispatch skipped: compute state invalid");
            return;
        }
        id<MTLComputeCommandEncoder> encoder = getOrCreateComputeEncoder();
        auto* pipeline = static_cast<ComputePipeline*>(m_CurrentComputeState.pipeline);
        if (!encoder || !pipeline)
        {
            if (traceMetalRuntime())
                m_Context.warning("[metal3-trace] dispatch skipped: encoder/pipeline missing");
            return;
        }
        MTLSize threadsPerGroup = pipeline->threadsPerGroup;
        [encoder dispatchThreadgroups:MTLSizeMake(groupsX, groupsY, groupsZ) threadsPerThreadgroup:threadsPerGroup];
    }

    void CommandList::applyGraphicsStateToEncoder(id<MTLRenderCommandEncoder> encoder, const GraphicsState& state)
    {
        auto* pipeline = static_cast<GraphicsPipeline*>(state.pipeline);
        if (!encoder || !pipeline)
            return;

        m_GeometryEmulationDrawStateValid = false;
        m_GeometryEmulationVertexBuffers = nil;
        m_GeometryEmulationVertexBuffersOffset = 0;

        RenderEncoderStateCache& cache = m_RenderEncoderState;
        const bool firstBind = !cache.valid;

        if (firstBind || cache.pipeline != pipeline)
        {
            [encoder setRenderPipelineState:pipeline->pipeline];
            cache.pipeline = pipeline;
        }
        if (firstBind || cache.depthStencilState != pipeline->depthStencilState)
        {
            [encoder setDepthStencilState:pipeline->depthStencilState];
            cache.depthStencilState = pipeline->depthStencilState;
        }
        if (firstBind || cache.fillMode != pipeline->fillMode)
        {
            [encoder setTriangleFillMode:pipeline->fillMode];
            cache.fillMode = pipeline->fillMode;
        }
        if (firstBind || cache.cullMode != pipeline->cullMode)
        {
            [encoder setCullMode:pipeline->cullMode];
            cache.cullMode = pipeline->cullMode;
        }
        if (firstBind || cache.frontWinding != pipeline->frontWinding)
        {
            [encoder setFrontFacingWinding:pipeline->frontWinding];
            cache.frontWinding = pipeline->frontWinding;
        }

        const float depthBias = float(pipeline->desc.renderState.rasterState.depthBias);
        const float slopeScale = pipeline->desc.renderState.rasterState.slopeScaledDepthBias;
        const float depthBiasClamp = pipeline->desc.renderState.rasterState.depthBiasClamp;
        if (firstBind || cache.depthBias != depthBias || cache.slopeScale != slopeScale || cache.depthBiasClamp != depthBiasClamp)
        {
            [encoder setDepthBias:depthBias slopeScale:slopeScale clamp:depthBiasClamp];
            cache.depthBias = depthBias;
            cache.slopeScale = slopeScale;
            cache.depthBiasClamp = depthBiasClamp;
        }

        if (state.viewport.viewports.size() == 1)
        {
            const Viewport& vp = state.viewport.viewports[0];
            const MTLViewport mtlVp{ vp.minX, vp.minY, vp.width(), vp.height(), vp.minZ, vp.maxZ };
            if (!cache.hasViewport ||
                cache.viewport.originX != mtlVp.originX || cache.viewport.originY != mtlVp.originY ||
                cache.viewport.width != mtlVp.width || cache.viewport.height != mtlVp.height ||
                cache.viewport.znear != mtlVp.znear || cache.viewport.zfar != mtlVp.zfar)
            {
                [encoder setViewport:mtlVp];
                cache.viewport = mtlVp;
                cache.hasViewport = true;
            }
        }
        else if (!state.viewport.viewports.empty())
        {
            for (const Viewport& vp : state.viewport.viewports)
                [encoder setViewport:MTLViewport{ vp.minX, vp.minY, vp.width(), vp.height(), vp.minZ, vp.maxZ }];
            cache.hasViewport = false;
        }

        if (state.viewport.scissorRects.size() == 1)
        {
            const Rect& rect = state.viewport.scissorRects[0];
            const MTLScissorRect mtlScissor{ NSUInteger(rect.minX), NSUInteger(rect.minY), NSUInteger(rect.width()), NSUInteger(rect.height()) };
            if (!cache.hasScissor ||
                cache.scissor.x != mtlScissor.x || cache.scissor.y != mtlScissor.y ||
                cache.scissor.width != mtlScissor.width || cache.scissor.height != mtlScissor.height)
            {
                [encoder setScissorRect:mtlScissor];
                cache.scissor = mtlScissor;
                cache.hasScissor = true;
            }
        }
        else if (!state.viewport.scissorRects.empty())
        {
            for (const Rect& rect : state.viewport.scissorRects)
                [encoder setScissorRect:MTLScissorRect{ NSUInteger(rect.minX), NSUInteger(rect.minY), NSUInteger(rect.width()), NSUInteger(rect.height()) }];
            cache.hasScissor = false;
        }

        if (!pipeline->usesGeometryEmulation)
        {
            for (const VertexBufferBinding& vb : state.vertexBuffers)
            {
                auto* buffer = static_cast<Buffer*>(vb.buffer);
                id<MTLBuffer> nativeBuf = buffer ? buffer->buffer : nil;
                const NSUInteger offset = NSUInteger(vb.offset);
                if (vb.slot < c_MaxVertexAttributes)
                {
                    if (!cache.vertexBufferBound[vb.slot] ||
                        cache.vertexBuffers[vb.slot] != nativeBuf ||
                        cache.vertexBufferOffsets[vb.slot] != offset)
                    {
                        [encoder setVertexBuffer:nativeBuf offset:offset atIndex:c_MscVertexBufferBindPoint + vb.slot];
                        cache.vertexBuffers[vb.slot] = nativeBuf;
                        cache.vertexBufferOffsets[vb.slot] = offset;
                        cache.vertexBufferBound[vb.slot] = true;
                    }
                }
                else
                {
                    [encoder setVertexBuffer:nativeBuf offset:offset atIndex:c_MscVertexBufferBindPoint + vb.slot];
                }
            }
        }

        cache.valid = true;

        applyGraphicsBindings(encoder, state);

        if (pipeline->usesGeometryEmulation)
        {
            if (@available(macOS 13.0, *))
            {
                m_GeometryEmulationDrawStateValid = bindGeometryEmulationVertexBuffers(encoder, *pipeline, state);
                bindGraphicsArgumentTable(encoder, state.bindings, pipeline->objectBindingPlan, MTLRenderStageObject);
                bindGraphicsArgumentTable(encoder, state.bindings, pipeline->meshBindingPlan, MTLRenderStageMesh);
                if (pipeline->desc.PS)
                {
                    bindGraphicsArgumentTable(encoder, state.bindings, pipeline->fragmentBindingPlan, MTLRenderStageFragment);
                }
            }
            else if (traceMetalRuntime())
            {
                m_Context.warning("[metal3-trace] geometry-emulation graphics state requires object/mesh stage binding support");
            }
            return;
        }

        bindGraphicsArgumentTable(encoder, state.bindings, pipeline->vertexBindingPlan, MTLRenderStageVertex);
        if (pipeline->desc.PS)
        {
            bindGraphicsArgumentTable(encoder, state.bindings, pipeline->fragmentBindingPlan, MTLRenderStageFragment);
        }
    }

    ArgumentTableAllocation CommandList::createArgumentTable(const MetalStageBindingPlan& plan, const BindingSetVector& bindingSets, bool persistent)
    {
        ArgumentTableAllocation allocation;
        if (!plan.valid || plan.resourceCount == 0)
            return allocation;

        const size_t tableSize = sizeof(IRDescriptorTableEntry) * size_t(plan.resourceCount);
        if (persistent)
        {
            allocation = m_PersistentArgumentTableCache.allocate(tableSize, 256);
        }
        else
        {
            UploadAllocation upload = m_ArgumentTableManager.suballocate(tableSize, 256);
            allocation.buffer = upload.buffer;
            allocation.offset = upload.offset;
            allocation.cpuAddress = upload.cpuAddress;
        }
        if (!allocation.buffer || !allocation.cpuAddress)
            return ArgumentTableAllocation{};

        ++m_ArgumentTableAllocationCount;

        auto* entries = static_cast<IRDescriptorTableEntry*>(allocation.cpuAddress);
        std::memset(entries, 0, tableSize);

        const bool traceArgumentTable = traceMetalRuntime();
        if (traceArgumentTable)
        {
            static int tableLogCount = 0;
            if (tableLogCount++ < 64)
                m_Context.info("[metal3-trace] descriptor table: shader='" + plan.debugName +
                    "' stage=" + std::string(utils::ShaderStageToString(plan.stage)) +
                    " resources=" + std::to_string(plan.resourceCount));
        }

        for (const MetalBindingPlanEntry& planEntry : plan.entries)
        {
            if (planEntry.argumentIndex >= plan.resourceCount)
                continue;

            if (!planEntry.layoutMatched)
            {
                if (traceArgumentTable)
                {
                    static int unmatchedPlanLogCount = 0;
                    if (unmatchedPlanLogCount++ < 64)
                        m_Context.warning("[metal3-trace] reflected " +
                            std::string(utils::ShaderStageToString(plan.stage)) +
                            " binding has no NVRHI layout match: arg=" + std::to_string(planEntry.argumentIndex) +
                            " slot=" + std::to_string(planEntry.slot) +
                            " space=" + std::to_string(planEntry.space));
                }
                continue;
            }

            const MetalBindingResource* resource = findArgumentTableResource(bindingSets, planEntry);
            if (resource)
            {
                const bool encodedResource = encodeArgumentTableEntry(&entries[planEntry.argumentIndex], *resource);
                if (!encodedResource && traceArgumentTable)
                {
                    static int failedEncodeLogCount = 0;
                    if (failedEncodeLogCount++ < 64)
                        m_Context.warning("[metal3-trace] failed to encode descriptor entry: shader='" + plan.debugName +
                            "' stage=" + std::string(utils::ShaderStageToString(plan.stage)) +
                            " arg=" + std::to_string(planEntry.argumentIndex) +
                            " slot=" + std::to_string(planEntry.slot) +
                            " space=" + std::to_string(planEntry.space) +
                            " type=" + resourceTypeName(resource->type));
                }
            }
            else if (traceArgumentTable)
            {
                static int missingResourceLogCount = 0;
                if (missingResourceLogCount++ < 64)
                    m_Context.warning("[metal3-trace] no binding-set resource for reflected " +
                        std::string(utils::ShaderStageToString(plan.stage)) +
                        " binding: arg=" + std::to_string(planEntry.argumentIndex) +
                        " slot=" + std::to_string(planEntry.slot) +
                        " space=" + std::to_string(planEntry.space));
            }
        }

        return allocation;
    }

    ArgumentTableAllocation CommandList::getOrCreateArgumentTable(const MetalStageBindingPlan& plan, const BindingSetVector& bindingSets)
    {
        ArgumentTableAllocation allocation;
        if (!plan.valid || plan.resourceCount == 0)
        {
            if (!plan.valid && traceMetalRuntime())
            {
                static int invalidPlanLogCount = 0;
                if (invalidPlanLogCount++ < 32)
                    m_Context.warning("[metal3-trace] missing reflected binding plan for " +
                        std::string(utils::ShaderStageToString(plan.stage)) + "; regular shader resources are not directly bound");
            }
            return allocation;
        }

        if (plan.hasVolatileConstantBuffer)
            return createArgumentTable(plan, bindingSets, false);

        const MetalArgumentTableCacheKey key = makeArgumentTableCacheKey(plan, bindingSets);
        const bool canPersist = !bindingSetsHaveDynamicNativeResources(plan, bindingSets);
        if (canPersist)
        {
            if (m_PersistentArgumentTableCache.find(key, allocation))
                return allocation;

            allocation = createArgumentTable(plan, bindingSets, true);
            if (allocation.buffer)
                m_PersistentArgumentTableCache.insert(key, allocation);
            return allocation;
        }

        auto it = m_TransientArgumentTableCache.find(key);
        if (it != m_TransientArgumentTableCache.end())
            return it->second;

        allocation = createArgumentTable(plan, bindingSets, false);
        if (allocation.buffer)
            m_TransientArgumentTableCache.emplace(key, allocation);
        return allocation;
    }

    void CommandList::bindGraphicsArgumentTable(
        id<MTLRenderCommandEncoder> encoder,
        const BindingSetVector& bindingSets,
        const MetalStageBindingPlan& plan,
        MTLRenderStages stages)
    {
        const ArgumentTableAllocation allocation = getOrCreateArgumentTable(plan, bindingSets);
        if (!allocation.buffer)
            return;

        bool tableChanged = false;
        if ((stages & MTLRenderStageVertex) != 0)
        {
            if (m_RenderEncoderState.vertexArgTable.buffer != allocation.buffer ||
                m_RenderEncoderState.vertexArgTable.offset != allocation.offset)
            {
                [encoder setVertexBuffer:allocation.buffer offset:allocation.offset atIndex:kIRArgumentBufferBindPoint];
                m_RenderEncoderState.vertexArgTable = { allocation.buffer, allocation.offset };
                tableChanged = true;
            }
        }
        if ((stages & MTLRenderStageFragment) != 0)
        {
            if (m_RenderEncoderState.fragmentArgTable.buffer != allocation.buffer ||
                m_RenderEncoderState.fragmentArgTable.offset != allocation.offset)
            {
                [encoder setFragmentBuffer:allocation.buffer offset:allocation.offset atIndex:kIRArgumentBufferBindPoint];
                m_RenderEncoderState.fragmentArgTable = { allocation.buffer, allocation.offset };
                tableChanged = true;
            }
        }
        if (@available(macOS 13.0, *))
        {
            if ((stages & MTLRenderStageObject) != 0)
            {
                if (m_RenderEncoderState.objectArgTable.buffer != allocation.buffer ||
                    m_RenderEncoderState.objectArgTable.offset != allocation.offset)
                {
                    [encoder setObjectBuffer:allocation.buffer offset:allocation.offset atIndex:kIRArgumentBufferBindPoint];
                    m_RenderEncoderState.objectArgTable = { allocation.buffer, allocation.offset };
                    tableChanged = true;
                }
            }
            if ((stages & MTLRenderStageMesh) != 0)
            {
                if (m_RenderEncoderState.meshArgTable.buffer != allocation.buffer ||
                    m_RenderEncoderState.meshArgTable.offset != allocation.offset)
                {
                    [encoder setMeshBuffer:allocation.buffer offset:allocation.offset atIndex:kIRArgumentBufferBindPoint];
                    m_RenderEncoderState.meshArgTable = { allocation.buffer, allocation.offset };
                    tableChanged = true;
                }
            }
        }

        if (tableChanged)
            [encoder useResource:allocation.buffer usage:MTLResourceUsageRead stages:stages];

        useArgumentTableResources(encoder, bindingSets, plan, stages);
    }

    bool CommandList::prepareGeometryEmulationVertexBuffers(
        const GraphicsPipeline& pipeline,
        const GraphicsState& state,
        id<MTLBuffer> __strong& outBuffer,
        NSUInteger& outOffset,
        std::vector<__unsafe_unretained id<MTLResource>>* outUsedVertexBuffers)
    {
        auto* inputLayout = static_cast<InputLayout*>(pipeline.desc.inputLayout.Get());
        if (!inputLayout)
        {
            if (traceMetalRuntime())
                m_Context.warning("[metal3-trace] geometry-emulation pipeline has no input layout for IRRuntimeVertexBuffers");
            return false;
        }

        std::array<uint32_t, c_IrRuntimeVertexBufferCount> strides{};
        std::array<bool, c_IrRuntimeVertexBufferCount> requiredSlots{};
        for (const VertexAttributeDesc& attr : inputLayout->attributes)
        {
            if (attr.bufferIndex >= c_IrRuntimeVertexBufferCount)
                return false;
            requiredSlots[attr.bufferIndex] = true;
            strides[attr.bufferIndex] = attr.elementStride;
        }

        IRRuntimeVertexBuffers vertexBuffers{};
        std::array<bool, c_IrRuntimeVertexBufferCount> boundSlots{};
        for (const VertexBufferBinding& vb : state.vertexBuffers)
        {
            if (vb.slot >= c_IrRuntimeVertexBufferCount)
                return false;
            if (!requiredSlots[vb.slot])
                continue;

            auto* buffer = static_cast<Buffer*>(vb.buffer);
            if (!buffer || !buffer->buffer || strides[vb.slot] == 0 || vb.offset > buffer->desc.byteSize)
                return false;

            const uint64_t remainingBytes = buffer->desc.byteSize - vb.offset;
            vertexBuffers[vb.slot].addr = buffer->getGpuVirtualAddress() + vb.offset;
            vertexBuffers[vb.slot].length = uint32_t(std::min<uint64_t>(remainingBytes, std::numeric_limits<uint32_t>::max()));
            vertexBuffers[vb.slot].stride = strides[vb.slot];
            boundSlots[vb.slot] = true;

            if (outUsedVertexBuffers)
                outUsedVertexBuffers->push_back(buffer->buffer);
        }

        for (uint32_t slot = 0; slot < c_IrRuntimeVertexBufferCount; ++slot)
        {
            if (requiredSlots[slot] && !boundSlots[slot])
                return false;
        }

        UploadAllocation allocation = m_UploadManager.suballocate(sizeof(IRRuntimeVertexBuffers), 256);
        if (!allocation.buffer || !allocation.cpuAddress)
            return false;

        std::memcpy(allocation.cpuAddress, vertexBuffers, sizeof(IRRuntimeVertexBuffers));
        outBuffer = allocation.buffer;
        outOffset = allocation.offset;
        return true;
    }

    bool CommandList::bindGeometryEmulationVertexBuffers(
        id<MTLRenderCommandEncoder> encoder,
        const GraphicsPipeline& pipeline,
        const GraphicsState& state)
    {
        id<MTLBuffer> tableBuffer = nil;
        NSUInteger tableOffset = 0;
        std::vector<__unsafe_unretained id<MTLResource>> usedVertexBuffers;
        if (!prepareGeometryEmulationVertexBuffers(pipeline, state, tableBuffer, tableOffset, &usedVertexBuffers))
            return false;

        if (!usedVertexBuffers.empty())
        {
            [encoder useResources:usedVertexBuffers.data()
                            count:usedVertexBuffers.size()
                            usage:MTLResourceUsageRead
                           stages:MTLRenderStageObject];
        }

        m_GeometryEmulationVertexBuffers = tableBuffer;
        m_GeometryEmulationVertexBuffersOffset = tableOffset;
        [encoder setObjectBuffer:tableBuffer offset:tableOffset atIndex:0];
        [encoder useResource:tableBuffer usage:MTLResourceUsageRead stages:MTLRenderStageObject];
        return true;
    }

    // Keeps binding sets alive for the duration of this command list.
    void CommandList::applyGraphicsBindings(id<MTLRenderCommandEncoder> encoder, const GraphicsState& state)
    {
        (void)encoder;
        const bool trace = traceMetalRuntime();
        for (IBindingSet* bindingSet : state.bindings)
        {
            auto* set = static_cast<BindingSet*>(bindingSet);
            if (!set) continue;
            referenceBindingSet(set);
            if (trace)
            {
                for (const BindingSetItem& item : set->desc.bindings)
                {
                    if (!item.resourceHandle)
                        m_Context.warning("[metal3-trace] graphics binding has null resource: type=" +
                            std::string(resourceTypeName(item.type)) + " slot=" + std::to_string(item.slot));
                }
            }
        }
    }

    void CommandList::applyComputeBindings(id<MTLComputeCommandEncoder> encoder, const ComputeState& state)
    {
        (void)encoder;
        const bool trace = traceMetalRuntime();
        for (IBindingSet* bindingSet : state.bindings)
        {
            auto* set = static_cast<BindingSet*>(bindingSet);
            if (!set) continue;
            referenceBindingSet(set);
            if (trace)
            {
                for (const BindingSetItem& item : set->desc.bindings)
                {
                    if (!item.resourceHandle)
                        m_Context.warning("[metal3-trace] compute binding has null resource: type=" +
                            std::string(resourceTypeName(item.type)) + " slot=" + std::to_string(item.slot));
                }
            }
        }
    }

    void CommandList::referenceBindingSet(BindingSet* bindingSet)
    {
        if (!bindingSet)
            return;
        for (const BindingSet* existing : m_ReferencedBindingSetPtrs)
        {
            if (existing == bindingSet)
                return;
        }
        m_ReferencedBindingSetPtrs.push_back(bindingSet);
        m_ReferencedBindingSets.push_back(bindingSet);
    }

    // ---- stubs ----

    void CommandList::copyTexture(IStagingTexture* dest, const TextureSlice& destSlice, ITexture* src, const TextureSlice& srcSlice)
    {
        auto* staging = static_cast<StagingTexture*>(dest);
        auto* texture = static_cast<Texture*>(src);
        if(!staging || !staging->buffer || !texture || !texture->texture)
            return;

        const TextureSlice dstResolved = destSlice.resolve(staging->desc);
        const TextureSlice srcResolved = srcSlice.resolve(texture->desc);

        // the staging implementation supports one complete 2D color
        // subresource. Arrays, mips, compressed formats, and partial copies
        // require per subresource staging layouts. not in scope rn!!!
        if (dstResolved.arraySlice != 0 || dstResolved.mipLevel != 0 ||
            dstResolved.x != 0 || dstResolved.y != 0 || dstResolved.z != 0 ||
            dstResolved.width != staging->desc.width ||
            dstResolved.height != staging->desc.height || dstResolved.depth != 1 ||
            texture->desc.dimension != TextureDimension::Texture2D ||
            texture->desc.sampleCount != 1 ||
            texture->desc.format != staging->desc.format ||
            srcResolved.x != 0 || srcResolved.y != 0 || srcResolved.z != 0 ||
            srcResolved.width != staging->desc.width ||
            srcResolved.height != staging->desc.height ||
            srcResolved.depth != 1)
        {
            m_Context.error("[nvrhi] Unsupported Metal staging texture copy.");
            return;
        }
        flushPendingIndirectDraws();
        flushPendingClearsForTexture(texture->texture);

        id<MTLBlitCommandEncoder> blit = getOrCreateBlitEncoder();
        [blit copyFromTexture:texture->texture
              sourceSlice:srcResolved.arraySlice
              sourceLevel:srcResolved.mipLevel
             sourceOrigin:MTLOriginMake(
                 srcResolved.x, srcResolved.y, srcResolved.z)
               sourceSize:MTLSizeMake(
                 srcResolved.width, srcResolved.height, 1)
                 toBuffer:staging->buffer
            destinationOffset:0
            destinationBytesPerRow:staging->rowPitch
            destinationBytesPerImage:staging->imageBytes];
}

    void CommandList::copyTexture(ITexture* dest, const TextureSlice& destSlice, IStagingTexture* src, const TextureSlice& srcSlice)
    {
        auto* texture = static_cast<Texture*>(dest);
        auto* staging = static_cast<StagingTexture*>(src);
        if (!texture || !texture->texture || !staging || !staging->buffer ||
            staging->cpuAccess != CpuAccessMode::Write)
            return;

        const TextureSlice dstResolved = destSlice.resolve(texture->desc);
        const TextureSlice srcResolved = srcSlice.resolve(staging->desc);
        const FormatInfo& formatInfo = getFormatInfo(staging->desc.format);
        const bool supportedDimension =
            texture->desc.dimension == TextureDimension::Texture2D ||
            texture->desc.dimension == TextureDimension::Texture2DArray;

        if (!supportedDimension || texture->desc.sampleCount != 1 ||
            texture->desc.format != staging->desc.format ||
            formatInfo.kind == FormatKind::DepthStencil || formatInfo.blockSize != 1 ||
            formatInfo.bytesPerBlock == 0 ||
            srcResolved.arraySlice != 0 || srcResolved.mipLevel != 0 ||
            srcResolved.z != 0 || srcResolved.depth != 1 ||
            dstResolved.z != 0 || dstResolved.depth != 1 ||
            srcResolved.width != dstResolved.width ||
            srcResolved.height != dstResolved.height ||
            srcResolved.x > staging->desc.width ||
            srcResolved.width > staging->desc.width - srcResolved.x ||
            srcResolved.y > staging->desc.height ||
            srcResolved.height > staging->desc.height - srcResolved.y)
        {
            m_Context.error("[nvrhi] Unsupported Metal staging texture copy.");
            return;
        }

        const NSUInteger sourceOffset =
            NSUInteger(srcResolved.y) * staging->rowPitch +
            NSUInteger(srcResolved.x) * formatInfo.bytesPerBlock;

        flushPendingIndirectDraws();
        flushPendingClearsForTexture(texture->texture);
        id<MTLBlitCommandEncoder> blit = getOrCreateBlitEncoder();
        [blit copyFromBuffer:staging->buffer
                sourceOffset:sourceOffset
           sourceBytesPerRow:staging->rowPitch
         sourceBytesPerImage:staging->rowPitch * NSUInteger(srcResolved.height)
                  sourceSize:MTLSizeMake(srcResolved.width, srcResolved.height, 1)
                   toTexture:texture->texture
            destinationSlice:dstResolved.arraySlice
            destinationLevel:dstResolved.mipLevel
           destinationOrigin:MTLOriginMake(dstResolved.x, dstResolved.y, 0)];

        if (texture->ownsTexture && !texture->desc.isRenderTarget && !texture->desc.isUAV)
        {
            if (std::find(m_BlitWrittenTextures.begin(), m_BlitWrittenTextures.end(), (id<MTLResource>)texture->texture) == m_BlitWrittenTextures.end())
                m_BlitWrittenTextures.push_back(texture->texture);
            m_RenderEncoderBlitTexturesSyncedStages = 0;
            m_ComputeEncoderBlitTexturesSynced = false;
        }
    }

    // TODO?: no push constant support yet
    void CommandList::setPushConstants(const void* data, size_t byteSize)
    {
        m_PushConstantSize = std::min(byteSize, m_PushConstants.size());
        if (data && m_PushConstantSize)
            std::memcpy(m_PushConstants.data(), data, m_PushConstantSize);
    }

    void CommandList::dispatchIndirect(uint32_t offsetBytes)
    {
        flushPendingIndirectDraws();
        if (!m_CurrentComputeStateValid)
        {
            if (traceMetalRuntime())
                m_Context.warning("[metal3-trace] dispatchIndirect skipped: compute state invalid");
            return;
        }
        id<MTLComputeCommandEncoder> encoder = getOrCreateComputeEncoder();
        auto* pipeline = static_cast<ComputePipeline*>(m_CurrentComputeState.pipeline);
        auto* indirectBuffer = static_cast<Buffer*>(m_CurrentComputeState.indirectParams);
        if (!encoder || !pipeline || !indirectBuffer || !indirectBuffer->buffer)
        {
            if (traceMetalRuntime())
                m_Context.warning("[metal3-trace] dispatchIndirect skipped: encoder/pipeline/indirectParams missing");
            return;
        }
        [encoder dispatchThreadgroupsWithIndirectBuffer:indirectBuffer->buffer
                                   indirectBufferOffset:offsetBytes
                                  threadsPerThreadgroup:pipeline->threadsPerGroup];
    }
    
    void CommandList::setMeshletState(const MeshletState& state) { m_CurrentMeshletState = state; m_CurrentMeshletStateValid = true; }
    void CommandList::dispatchMesh(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) { (void)groupsX; (void)groupsY; (void)groupsZ; }
    void CommandList::dispatchMeshIndirect(uint32_t offsetBytes, uint32_t maxDrawCount) { (void)offsetBytes; (void)maxDrawCount; }
    void CommandList::dispatchMeshIndirectCount(uint32_t paramOffsetBytes, uint32_t countOffsetBytes, uint32_t maxDrawCount) { (void)paramOffsetBytes; (void)countOffsetBytes; (void)maxDrawCount; }
    void CommandList::setRayTracingState(const rt::State& state) { m_CurrentRayTracingState = state; m_CurrentRayTracingStateValid = true; }
    void CommandList::dispatchRays(const rt::DispatchRaysArguments& args) { (void)args; }
    void CommandList::buildOpacityMicromap(rt::IOpacityMicromap* omm, const rt::OpacityMicromapDesc& desc) { (void)omm; (void)desc; }
    void CommandList::copyRaytracingAccelerationStructure(rt::IAccelStruct* destination, rt::IAccelStruct* source) { (void)destination; (void)source; }
    void CommandList::buildBottomLevelAccelStruct(rt::IAccelStruct* as, const rt::GeometryDesc* pGeometries, size_t numGeometries, rt::AccelStructBuildFlags buildFlags) { (void)as; (void)pGeometries; (void)numGeometries; (void)buildFlags; }
    void CommandList::compactBottomLevelAccelStructs() {}
    void CommandList::buildTopLevelAccelStruct(rt::IAccelStruct* as, const rt::InstanceDesc* pInstances, size_t numInstances, rt::AccelStructBuildFlags buildFlags) { (void)as; (void)pInstances; (void)numInstances; (void)buildFlags; }
    void CommandList::buildTopLevelAccelStructFromBuffer(rt::IAccelStruct* as, nvrhi::IBuffer* instanceBuffer, uint64_t instanceBufferOffset, size_t numInstances, rt::AccelStructBuildFlags buildFlags) { (void)as; (void)instanceBuffer; (void)instanceBufferOffset; (void)numInstances; (void)buildFlags; }
    void CommandList::executeMultiIndirectClusterOperation(const rt::cluster::OperationDesc& desc) { (void)desc; }
    void CommandList::convertCoopVecMatrices(coopvec::ConvertMatrixLayoutDesc const* convertDescs, size_t numDescs) { (void)convertDescs; (void)numDescs; }
    void CommandList::beginTimerQuery(ITimerQuery* query)
    {
        auto* timer = static_cast<TimerQuery*>(query);
        if (!timer || !trackedCmdBuffer ||
            timer->active.exchange(true, std::memory_order_acq_rel))
            return;
        
        flushPendingIndirectDraws();
        endEncoding();
        if (!static_cast<Device*>(m_Device)->acquireTimerQuerySamples(timer))
        {
            timer->active.store(false, std::memory_order_release);
            timer->complete.store(true, std::memory_order_release);
            return;
        }

        timer->time = 0.f;
        timer->attached = false;
        timer->commandBuffer = nil;
        timer->submitted.store(false, std::memory_order_release);
        timer->complete.store(false, std::memory_order_release);
        m_ActiveTimerQuery = timer;
    }

    void CommandList::endTimerQuery(ITimerQuery* query)
    {
        auto* timer = static_cast<TimerQuery*>(query);
        if (!timer || !trackedCmdBuffer ||
            !timer->active.exchange(false, std::memory_order_acq_rel))
            return;

        if (m_ActiveTimerQuery == timer)
        {
            flushPendingIndirectDraws();
            // Closing the encoder commits its end sample into the command
            // buffer before the next render-graph pass can begin.
            endEncoding();
            m_ActiveTimerQuery = nullptr;
        }

        if (timer->attached)
        {
            timer->submitted.store(true, std::memory_order_release);
            timer->commandBuffer = trackedCmdBuffer;
        }
        else
        {
            timer->complete.store(true, std::memory_order_release);
        }
    }
    void CommandList::setEnableAutomaticBarriers(bool enable) { (void)enable; }
    void CommandList::setResourceStatesForBindingSet(IBindingSet* bindingSet) { (void)bindingSet; }
    void CommandList::setEnableUavBarriersForTexture(ITexture* texture, bool enableBarriers) { (void)texture; (void)enableBarriers; }
    void CommandList::setEnableUavBarriersForBuffer(IBuffer* buffer, bool enableBarriers) { (void)buffer; (void)enableBarriers; }
    void CommandList::beginTrackingTextureState(ITexture* texture, TextureSubresourceSet subresources, ResourceStates stateBits) { (void)texture; (void)subresources; (void)stateBits; }
    void CommandList::beginTrackingBufferState(IBuffer* buffer, ResourceStates stateBits) { (void)buffer; (void)stateBits; }
    void CommandList::setTextureState(ITexture* texture, TextureSubresourceSet subresources, ResourceStates stateBits) { (void)texture; (void)subresources; (void)stateBits; }
    void CommandList::setBufferState(IBuffer* buffer, ResourceStates stateBits) { (void)buffer; (void)stateBits; }
    void CommandList::setAccelStructState(rt::IAccelStruct* as, ResourceStates stateBits) { (void)as; (void)stateBits; }
    void CommandList::setPermanentTextureState(ITexture* texture, ResourceStates stateBits) { (void)texture; (void)stateBits; }
    void CommandList::setPermanentBufferState(IBuffer* buffer, ResourceStates stateBits) { (void)buffer; (void)stateBits; }
    void CommandList::commitBarriers() {}
    ResourceStates CommandList::getTextureSubresourceState(ITexture* texture, ArraySlice arraySlice, MipLevel mipLevel) { (void)texture; (void)arraySlice; (void)mipLevel; return ResourceStates::Unknown; }
    ResourceStates CommandList::getBufferState(IBuffer* buffer) { (void)buffer; return ResourceStates::Unknown; }
    void CommandList::clearSamplerFeedbackTexture(ISamplerFeedbackTexture* texture) { (void)texture; }
    void CommandList::decodeSamplerFeedbackTexture(IBuffer* buffer, ISamplerFeedbackTexture* texture, Format format) { (void)buffer; (void)texture; (void)format; }
    void CommandList::setSamplerFeedbackTextureState(ISamplerFeedbackTexture* texture, ResourceStates stateBits) { (void)texture; (void)stateBits; }
    void CommandList::beginMarker(const char* name) { (void)name; }
    void CommandList::endMarker() {}
    nvrhi::IDevice* CommandList::getDevice() { return m_Device; }
}
