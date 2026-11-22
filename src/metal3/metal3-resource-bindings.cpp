#include "metal3-backend.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <cstdlib>
#include <sstream>
#include <unordered_set>

namespace nvrhi::metal3
{
    static constexpr uint32_t kMaxDirectSlotTableSize = 4096;

    static bool isSrvResourceType(ResourceType type)
    {
        return type == ResourceType::Texture_SRV ||
            type == ResourceType::TypedBuffer_SRV ||
            type == ResourceType::StructuredBuffer_SRV ||
            type == ResourceType::RawBuffer_SRV ||
            type == ResourceType::RayTracingAccelStruct;
    }

    static bool isUavResourceType(ResourceType type)
    {
        return type == ResourceType::Texture_UAV ||
            type == ResourceType::TypedBuffer_UAV ||
            type == ResourceType::StructuredBuffer_UAV ||
            type == ResourceType::RawBuffer_UAV ||
            type == ResourceType::SamplerFeedbackTexture_UAV;
    }

    static bool resourceTypeToMscArgumentType(ResourceType type, MscArgumentType& outType)
    {
        if (type == ResourceType::None || type == ResourceType::SamplerFeedbackTexture_UAV)
            return false;
        if (isSrvResourceType(type))
        {
            outType = MscArgumentType::SRV;
            return true;
        }
        if (isUavResourceType(type))
        {
            outType = MscArgumentType::UAV;
            return true;
        }
        if (type == ResourceType::ConstantBuffer || type == ResourceType::VolatileConstantBuffer)
        {
            outType = MscArgumentType::CBV;
            return true;
        }
        if (type == ResourceType::Sampler)
        {
            outType = MscArgumentType::Sampler;
            return true;
        }
        return false;
    }

    static bool argumentTypeMatchesResourceType(MscArgumentType argumentType, ResourceType resourceType)
    {
        switch (argumentType)
        {
        case MscArgumentType::SRV:
            return isSrvResourceType(resourceType);
        case MscArgumentType::UAV:
            return isUavResourceType(resourceType);
        case MscArgumentType::CBV:
            return resourceType == ResourceType::ConstantBuffer ||
                resourceType == ResourceType::VolatileConstantBuffer;
        case MscArgumentType::Sampler:
            return resourceType == ResourceType::Sampler;
        default:
            return false;
        }
    }

    static bool layoutVisibleToStage(const BindingLayoutDesc& desc, ShaderType stage)
    {
        return (desc.visibility & stage) != ShaderType::None;
    }

    // the way it should map is follows:
    // the default register space is space0 both GPU and CPU side code
    // if we provide the space with setRegisterSpaceAndDescriptorSet(val) explicitly,
    // the GPU reflected shader should match the same space too. else error out
    static bool layoutSpaceMayMatch(const BindingLayoutDesc& desc, uint32_t layoutIndex, uint32_t reflectedSpace)
    {
        (void)layoutIndex;
        return desc.registerSpace == reflectedSpace;
    }

    MetalStageBindingPlan createMetalStageBindingPlan(ShaderType stage, const MscShaderReflection& reflection)
    {
        MetalStageBindingPlan plan;
        plan.stage = stage;
        plan.valid = reflection.valid;
        plan.resourceCount = reflection.resourceCount;
        plan.entries.reserve(reflection.topLevelArgumentBuffer.size());

        for (const MscArgumentBinding& binding : reflection.topLevelArgumentBuffer)
        {
            MetalBindingPlanEntry entry;
            entry.argumentIndex = binding.index;
            entry.slot = binding.slot;
            entry.space = binding.space;
            entry.argumentType = binding.type;
            plan.entries.push_back(entry);
        }

        return plan;
    }

    // for every reflected resource, loop over binding layouts, reject ones with stage visibility
    // and/or layout space mismatch. per binding layout, loop over bindings, and assign the resource
    // cpu side, and move to the next after filling a MetalBindingPlanEntry struct
    MetalStageBindingPlan resolveMetalStageBindingPlan(const MetalStageBindingPlan& reflectedPlan, const BindingLayoutVector& pipelineLayouts)
    {
        static std::atomic<uint64_t> nextPlanId{ 1 };

        MetalStageBindingPlan plan = reflectedPlan;
        plan.uniqueId = nextPlanId.fetch_add(1, std::memory_order_relaxed);
        plan.hasVolatileConstantBuffer = false;
        plan.usedLayoutMask = 0;
        plan.srvCbvLayoutMask = 0;
        plan.uavLayoutMask = 0;

        for (MetalBindingPlanEntry& entry : plan.entries)
        {
            for (uint32_t layoutIndex = 0; layoutIndex < pipelineLayouts.size() && !entry.layoutMatched; ++layoutIndex)
            {
                auto* layout = static_cast<BindingLayout*>(pipelineLayouts[layoutIndex].Get());
                if (!layout || layout->isBindless)
                    continue;

                const BindingLayoutDesc& layoutDesc = layout->desc;
                if (!layoutVisibleToStage(layoutDesc, plan.stage) ||
                    !layoutSpaceMayMatch(layoutDesc, layoutIndex, entry.space))
                    continue;

                for (uint32_t itemIndex = 0; itemIndex < layoutDesc.bindings.size(); ++itemIndex)
                {
                    const BindingLayoutItem& item = layoutDesc.bindings[itemIndex];
                    const uint32_t itemArraySize = std::max(1u, item.getArraySize());
                    // check slot range AND type to find a match, else reject and move to next item
                    // in the binding set
                    if (entry.slot < item.slot ||
                        entry.slot >= item.slot + itemArraySize ||
                        !argumentTypeMatchesResourceType(entry.argumentType, item.type))
                        continue;

                    entry.layoutIndex = layoutIndex;
                    entry.layoutItemIndex = itemIndex;
                    entry.layoutType = item.type;
                    entry.layoutMatched = true;
                    if (layoutIndex < c_MaxBindingLayouts)
                    {
                        const uint8_t bit = uint8_t(1u << layoutIndex);
                        plan.usedLayoutMask |= bit;
                        if (entry.argumentType == MscArgumentType::UAV)
                            plan.uavLayoutMask |= bit;
                        else if (entry.argumentType == MscArgumentType::SRV || entry.argumentType == MscArgumentType::CBV)
                            plan.srvCbvLayoutMask |= bit;
                    }
                    if (entry.argumentType == MscArgumentType::CBV &&
                        entry.layoutType == ResourceType::VolatileConstantBuffer)
                    {
                        plan.hasVolatileConstantBuffer = true;
                    }
                    break;
                }
            }
        }

        return plan;
    }

    static MTLResourceUsage usageForBinding(ResourceType type)
    {
        switch (type)
        {
        case ResourceType::Texture_UAV:
        case ResourceType::TypedBuffer_UAV:
        case ResourceType::StructuredBuffer_UAV:
        case ResourceType::RawBuffer_UAV:
            return MTLResourceUsageRead | MTLResourceUsageWrite;
        default:
            return MTLResourceUsageRead;
        }
    }

    // Matches IRDescriptorTableSetBufferView/SetTexture/SetSampler in metal_irconverter_runtime.h
    // (verified by static_assert in metal3-commandlist.cpp).
    static EncodedDescriptorEntry preEncodeBufferDescriptor(id<MTLBuffer> buffer, NSUInteger offset, NSUInteger size)
    {
        // kIRBufSizeMask = 0xffffffffULL, kIRBufSizeOffset = 0, typedBuffer = false, textureViewOffsetInElements = 0
        EncodedDescriptorEntry entry;
        entry.gpuVA = buffer.gpuAddress + uint64_t(offset);
        entry.textureViewID = 0;
        entry.metadata = uint64_t(size) & 0xffffffffULL;
        return entry;
    }

    static EncodedDescriptorEntry preEncodeTextureDescriptor(id<MTLTexture> texture)
    {
        EncodedDescriptorEntry entry;
        entry.gpuVA = 0;
        entry.textureViewID = texture.gpuResourceID._impl;
        entry.metadata = 0;
        return entry;
    }

    static EncodedDescriptorEntry preEncodeSamplerDescriptor(id<MTLSamplerState> sampler, float lodBias)
    {
        EncodedDescriptorEntry entry;
        entry.gpuVA = sampler.gpuResourceID._impl;
        entry.textureViewID = 0;
        uint32_t encodedLodBias = 0;
        std::memcpy(&encodedLodBias, &lodBias, sizeof(float));
        entry.metadata = encodedLodBias;
        return entry;
    }

    // create a metal resource cache per nvrhi binding item
    static MetalBindingResource normalizeBindingResource(const BindingSetItem& item, uint32_t registerSpace, bool& outHasDynamicNativeResource)
    {
        MetalBindingResource entry;
        entry.type = item.type;
        entry.slot = item.slot;
        entry.arrayElement = item.arrayElement;
        entry.registerSpace = registerSpace;
        entry.usage = usageForBinding(item.type);

        if (item.resourceHandle)
            entry.resource = item.resourceHandle;

        switch (item.type)
        {
        // for textures, store id<MTLTexture>
        case ResourceType::Texture_SRV:
        case ResourceType::Texture_UAV:
        {
            auto* texture = static_cast<Texture*>(item.resourceHandle);
            entry.texture = texture ? texture->getView(item.format, item.subresources, item.dimension) : nil;
            if (texture)
            {
                // Render targets and UAV textures can be written by GPU passes within a
                // command buffer and therefore always participate in hazard tracking.
                // Pure read-only textures (e.g. the 1024-slot bindless gTextures array)
                // only need residency (covered by MTLResidencySet) unless written via
                // blit in the same command buffer.
                entry.isHazardTracked = texture->desc.isRenderTarget || texture->desc.isUAV || !texture->ownsTexture;
                if (!texture->ownsTexture)
                    outHasDynamicNativeResource = true;
                else if (entry.texture)
                {
                    entry.preEncodedEntry = preEncodeTextureDescriptor(entry.texture);
                    entry.hasPreEncodedEntry = true;
                }
            }
            break;
        }
        // for samplers, extract and store id<MTLSamplerState> + mip bias
        case ResourceType::Sampler:
        {
            auto* sampler = static_cast<Sampler*>(item.resourceHandle);
            entry.sampler = sampler ? sampler->sampler : nil;
            entry.samplerMipBias = sampler ? sampler->desc.mipBias : 0.f;
            if (entry.sampler)
            {
                entry.preEncodedEntry = preEncodeSamplerDescriptor(entry.sampler, entry.samplerMipBias);
                entry.hasPreEncodedEntry = true;
            }
            break;
        }

        // for all types of buffers, extract id<MTLBuffer>, offset, size
        case ResourceType::ConstantBuffer:
        case ResourceType::VolatileConstantBuffer:
        case ResourceType::StructuredBuffer_SRV:
        case ResourceType::StructuredBuffer_UAV:
        case ResourceType::TypedBuffer_SRV:
        case ResourceType::TypedBuffer_UAV:
        case ResourceType::RawBuffer_SRV:
        case ResourceType::RawBuffer_UAV:
        {
            auto* buffer = static_cast<Buffer*>(item.resourceHandle);
            if (buffer)
            {
                const BufferRange range = item.range.resolve(buffer->desc);
                entry.buffer = buffer->buffer;
                entry.bufferOffset = NSUInteger(range.byteOffset);
                entry.bufferSize = NSUInteger(range.byteSize);
                entry.isHazardTracked = true;
                if (item.type != ResourceType::VolatileConstantBuffer && entry.buffer)
                {
                    entry.preEncodedEntry = preEncodeBufferDescriptor(entry.buffer, entry.bufferOffset, entry.bufferSize);
                    entry.hasPreEncodedEntry = true;
                }
            }
            break;
        }
        default:
            break;
        }

        return entry;
    }

    const MetalBindingResource* BindingSet::findEntry(MscArgumentType argumentType, uint32_t slot) const
    {
        const uint8_t typeIndex = uint8_t(argumentType);
        const auto& directTable = slotToEntryIndex[typeIndex];
        if (slot < directTable.size())
        {
            const uint32_t entryIndex = directTable[slot];
            return entryIndex != ~0u ? &entries[entryIndex] : nullptr;
        }
        const auto& overflow = overflowSlotToEntryIndex[typeIndex];
        auto it = overflow.find(slot);
        return it != overflow.end() ? &entries[it->second] : nullptr;
    }
    SamplerHandle Device::createSampler(const SamplerDesc& d)
    {
        MTLSamplerDescriptor* sd = [[MTLSamplerDescriptor alloc] init];
        sd.minFilter = d.minFilter ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        sd.magFilter = d.magFilter ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        sd.mipFilter = d.mipFilter ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
        sd.sAddressMode = convertSamplerAddressMode(d.addressU);
        sd.tAddressMode = convertSamplerAddressMode(d.addressV);
        sd.rAddressMode = convertSamplerAddressMode(d.addressW);
        sd.lodBias = d.mipBias;
        sd.maxAnisotropy = NSUInteger(std::max(1.f, d.maxAnisotropy));
        sd.supportArgumentBuffers = YES;

        Sampler* sampler = new Sampler();
        sampler->desc = d;
        sampler->sampler = [m_Context.device newSamplerStateWithDescriptor:sd];
        if (!sampler->sampler)
        {
            delete sampler;
            return nullptr;
        }
        return SamplerHandle::Create(sampler);
    }

    BindingLayoutHandle Device::createBindingLayout(const BindingLayoutDesc& desc)
    {
        BindingLayout* layout = new BindingLayout();
        layout->desc = desc;
        return BindingLayoutHandle::Create(layout);
    }

    BindingSetHandle Device::createBindingSet(const BindingSetDesc& desc, IBindingLayout* layout)
    {
        static std::atomic<uint64_t> nextBindingSetId{ 1 };

        BindingSet* set = new BindingSet();
        set->desc = desc;
        set->layout = layout;
        set->uniqueId = nextBindingSetId.fetch_add(1, std::memory_order_relaxed);
        set->version = 1;

        uint32_t registerSpace = 0;
        if (layout && layout->getDesc())
            registerSpace = layout->getDesc()->registerSpace;

        set->resources.reserve(desc.bindings.size());
        set->entries.reserve(desc.bindings.size());

        std::array<uint32_t, 4> maxDirectSlot{};
        std::array<bool, 4> hasDirectSlot{};

        for (const BindingSetItem& item : desc.bindings)
        {
            if (item.resourceHandle)
                set->resources.emplace_back(item.resourceHandle);

            MetalBindingResource normalized = normalizeBindingResource(item, registerSpace, set->hasDynamicNativeResource);
            const uint32_t entryIndex = uint32_t(set->entries.size());
            set->entries.push_back(std::move(normalized));

            MscArgumentType argType = MscArgumentType::SRV;
            if (resourceTypeToMscArgumentType(item.type, argType))
            {
                const uint32_t effectiveSlot = item.slot + item.arrayElement;
                if (effectiveSlot < kMaxDirectSlotTableSize)
                {
                    const uint8_t ti = uint8_t(argType);
                    if (!hasDirectSlot[ti] || effectiveSlot > maxDirectSlot[ti])
                    {
                        maxDirectSlot[ti] = effectiveSlot;
                        hasDirectSlot[ti] = true;
                    }
                }
            }
        }

        for (uint8_t ti = 0; ti < 4; ++ti)
        {
            if (hasDirectSlot[ti])
                set->slotToEntryIndex[ti].assign(size_t(maxDirectSlot[ti]) + 1u, ~0u);
        }

        std::unordered_set<const void*> seenRead;
        std::unordered_set<const void*> seenHazardRead;
        std::unordered_set<const void*> seenReadWrite;

        for (uint32_t entryIndex = 0; entryIndex < set->entries.size(); ++entryIndex)
        {
            const MetalBindingResource& entry = set->entries[entryIndex];

            MscArgumentType argType = MscArgumentType::SRV;
            if (resourceTypeToMscArgumentType(entry.type, argType))
            {
                const uint32_t effectiveSlot = entry.slot + entry.arrayElement;
                const uint8_t ti = uint8_t(argType);
                if (effectiveSlot < set->slotToEntryIndex[ti].size())
                {
                    if (set->slotToEntryIndex[ti][effectiveSlot] == ~0u)
                        set->slotToEntryIndex[ti][effectiveSlot] = entryIndex;
                }
                else
                {
                    set->overflowSlotToEntryIndex[ti].emplace(effectiveSlot, entryIndex);
                }
            }

            if (entry.type == ResourceType::VolatileConstantBuffer)
            {
                set->hasVolatileBuffers = true;
                set->volatileBufferEntryIndices.push_back(entryIndex);
                continue;
            }

            id<MTLResource> nativeRes = nil;
            if (entry.texture)
                nativeRes = entry.texture;
            else if (entry.buffer)
                nativeRes = entry.buffer;

            if (!nativeRes)
                continue;

            const void* ptr = (__bridge const void*)nativeRes;
            if ((entry.usage & MTLResourceUsageWrite) != 0)
            {
                if (seenReadWrite.insert(ptr).second)
                    set->uniqueReadWriteResources.push_back(nativeRes);
            }
            else
            {
                if (seenRead.insert(ptr).second)
                    set->uniqueReadResources.push_back(nativeRes);
                if (entry.isHazardTracked && seenHazardRead.insert(ptr).second)
                    set->uniqueHazardTrackedReadResources.push_back(nativeRes);
            }
        }

        return BindingSetHandle::Create(set);
    }
}
