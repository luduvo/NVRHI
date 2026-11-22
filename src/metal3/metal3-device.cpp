#include "metal3-backend.h"
#include "nvrhi/common/misc.h"
#include "nvrhi/common/resource.h"
#include "nvrhi/nvrhi.h"
#include "nvrhi/utils.h"
#include <Metal/Metal.h>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <objc/NSObjCRuntime.h>

namespace nvrhi::metal3
{
    void MTL3Context::error(const std::string& message) const
    {
        if (messageCallback)
            messageCallback->message(MessageSeverity::Error, message.c_str());
    }
    void MTL3Context::warning(const std::string& message) const
    {
        if (messageCallback)
            messageCallback->message(MessageSeverity::Warning, message.c_str());
    }

    void MTL3Context::info(const std::string& message) const
    {
        if (messageCallback)
            messageCallback->message(MessageSeverity::Info, message.c_str());
    }

    ResidencyManager::ResidencyManager(id<MTLDevice> device, id<MTLCommandQueue> queue)
        : m_Queue(queue)
    {
        if (@available(macOS 15.0, *))
        {
            if (!device || !queue)
                return;
            @autoreleasepool
            {
                MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
                desc.initialCapacity = 256;
                desc.label = @"NVRHI Metal3 ResidencySet";
                NSError* error = nil;
                id<MTLResidencySet> set = [device newResidencySetWithDescriptor:desc error:&error];
                if (set)
                {
                    [set commit];
                    [queue addResidencySet:set];
                    m_ResidencySet = set;
                    m_Enabled = true;
                }
            }
        }
    }

    ResidencyManager::~ResidencyManager()
    {
        if (@available(macOS 15.0, *))
        {
            if (m_ResidencySet && m_Queue)
                [m_Queue removeResidencySet:(id<MTLResidencySet>)m_ResidencySet];
        }
        m_ResidencySet = nil;
        m_Queue = nil;
    }

    void ResidencyManager::addAllocation(id allocation)
    {
        if (!m_Enabled || !allocation)
            return;
        if (@available(macOS 15.0, *))
        {
            std::lock_guard<std::mutex> lock(m_Mutex);
            [(id<MTLResidencySet>)m_ResidencySet addAllocation:(id<MTLAllocation>)allocation];
            m_Dirty.store(true, std::memory_order_release);
        }
    }

    void ResidencyManager::removeAllocation(id allocation)
    {
        if (!m_Enabled || !allocation)
            return;
        if (@available(macOS 15.0, *))
        {
            std::lock_guard<std::mutex> lock(m_Mutex);
            [(id<MTLResidencySet>)m_ResidencySet removeAllocation:(id<MTLAllocation>)allocation];
            m_Dirty.store(true, std::memory_order_release);
        }
    }

    void ResidencyManager::commitIfNeeded()
    {
        if (!m_Enabled || !m_Dirty.load(std::memory_order_acquire))
            return;
        if (@available(macOS 15.0, *))
        {
            std::lock_guard<std::mutex> lock(m_Mutex);
            if (m_Dirty.exchange(false, std::memory_order_acq_rel))
                [(id<MTLResidencySet>)m_ResidencySet commit];
        }
    }

    // device creation
    DeviceHandle createDevice(const DeviceDesc& desc)
    {
        Device* device = new Device(desc);
        return DeviceHandle::Create(device);
    }
    Device::Device(const DeviceDesc& desc)
        : m_AftermathEnabled(false)
    {
        m_Context.device = desc.pDevice;
        m_Context.logBufferLifetime = desc.logBufferLifetime;
        m_Context.messageCallback = desc.errorCB;

        if([m_Context.device supportsFamily:MTLGPUFamilyMetal3] == NO)
        {
            m_Context.error("[nvrhi] Metal 3 unsupported!");
        }
        else m_Context.info("[nvrhi] Metal 3 supported");

        // queues, resoureces reserve, allocation, etc...
        m_Context.commonQueue = desc.commonQueue;
        m_Context.residencyManager = std::make_shared<ResidencyManager>(m_Context.device, m_Context.commonQueue);

        if (m_Context.device)
        {
            m_SharedEvent = [m_Context.device newSharedEvent];
            if (m_SharedEvent)
            {
                m_SharedEventQueue = dispatch_queue_create("nvrhi.metal3.shared_event", DISPATCH_QUEUE_SERIAL);
                m_SharedEventListener = [[MTLSharedEventListener alloc] initWithDispatchQueue:m_SharedEventQueue];
            }
        }
    }

    Device::~Device()
    {
        waitForIdle();
        m_SharedEventListener = nil;
        m_SharedEvent = nil;
        m_SharedEventQueue = nil;
    }

    Object Device::getNativeObject(ObjectType objectType)
    {
        switch (objectType)
        {
        case ObjectTypes::MTL3_Device:
            return Object((__bridge void*)m_Context.device);
        case ObjectTypes::Nvrhi_Metal3_Device:
            return Object(this);
        default:
            return nullptr;
        }
    }

    GraphicsAPI Device::getGraphicsAPI()
    {
        return GraphicsAPI::METAL3;
    }
    // placeholders
    Object Device::getNativeQueue(ObjectType objectType, CommandQueue queue)
    {
        (void)queue;
        if (objectType == ObjectTypes::MTL3_CommandQueue)
            return Object((__bridge void*)m_Context.commonQueue);
        return nullptr;
    }

    void Device::commitCommandBufferLocked(id<MTLCommandBuffer> cb, id<CAMetalDrawable> drawable)
    {
        if (!cb)
            return;

        if (m_Context.residencyManager)
            m_Context.residencyManager->commitIfNeeded();

        if (drawable)
            [cb presentDrawable:drawable];

        const uint64_t signalValue = ++m_SubmittedEventValue;
        if (m_SharedEvent)
            [cb encodeSignalEvent:m_SharedEvent value:signalValue];

        [cb commit];
    }

    void Device::deferNextCommitForPresent()
    {
        std::lock_guard<std::mutex> lock(m_QueueMutex);
        m_DeferNextCommit = true;
    }

    bool Device::presentAndCommit(id<CAMetalDrawable> drawable)
    {
        if (!drawable || !m_Context.commonQueue)
            return false;

        std::lock_guard<std::mutex> lock(m_QueueMutex);
        m_DeferNextCommit = false;
        id<MTLCommandBuffer> cb = m_PendingCommitCommandBuffer;
        m_PendingCommitCommandBuffer = nil;
        if (!cb)
            cb = [m_Context.commonQueue commandBuffer];
        if (!cb)
            return false;

        commitCommandBufferLocked(cb, drawable);
        return true;
    }

    void Device::flushPendingCommandBuffer()
    {
        std::lock_guard<std::mutex> lock(m_QueueMutex);
        m_DeferNextCommit = false;
        if (m_PendingCommitCommandBuffer)
        {
            commitCommandBufferLocked(m_PendingCommitCommandBuffer, nil);
            m_PendingCommitCommandBuffer = nil;
        }
    }

    bool Device::waitForIdle()
    {
        uint64_t target = 0;
        {
            std::lock_guard<std::mutex> lock(m_QueueMutex);
            m_DeferNextCommit = false;
            if (m_PendingCommitCommandBuffer)
            {
                commitCommandBufferLocked(m_PendingCommitCommandBuffer, nil);
                m_PendingCommitCommandBuffer = nil;
            }
            target = m_SubmittedEventValue;
        }

        if (m_SharedEvent && m_SharedEventListener)
        {
            if (target > 0 && m_SharedEvent.signaledValue < target)
            {
                dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                [m_SharedEvent notifyListener:m_SharedEventListener
                                      atValue:target
                                        block:^(id<MTLSharedEvent>, uint64_t) {
                    dispatch_semaphore_signal(sem);
                }];
                dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            }
            return true;
        }

        id<MTLCommandBuffer> commandBuffer = [m_Context.commonQueue commandBuffer];
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];
        return true;
    }

    void Device::runGarbageCollection()
    {
    }

    HeapHandle Device::createHeap(const HeapDesc& d)
    {
        (void)d;
        m_Context.warning("[nvrhi] Metal3 heaps are not implemented; using placed resources is unsupported.");
        return nullptr;
    }

    MemoryRequirements Device::getTextureMemoryRequirements(ITexture* texture)
    {
        MemoryRequirements result{};
        if (texture)
        {
            Texture* t = checked_cast<Texture*>(texture);
            result.size = t->memSize;
            result.alignment = t->memAlign;
        }
        return result;
    }

    bool Device::bindTextureMemory(ITexture* texture, IHeap* heap, uint64_t offset)
    {
        (void)texture; (void)heap; (void)offset;
        return false;
    }

    static NSUInteger align_up(NSUInteger value, NSUInteger alignment)
    {
        return (value + alignment -1u) & ~(alignment - 1u);
    }

    StagingTextureHandle Device::createStagingTexture(const TextureDesc& d, CpuAccessMode cpuAccess)
    {
        const FormatInfo& formatInfo = getFormatInfo(d.format);

        // the staging implementation handles single-subresource 2D
        // color textures. BCn, depth/stencil, array, and mip
        // layouts need per subresource footprints. not in scope rn!!
        if ((cpuAccess != CpuAccessMode::Read && cpuAccess != CpuAccessMode::Write) ||
            d.dimension != TextureDimension::Texture2D ||
            d.sampleCount != 1 || d.mipLevels != 1 || d.arraySize != 1 ||
            formatInfo.kind == FormatKind::DepthStencil || formatInfo.blockSize != 1 ||
            formatInfo.bytesPerBlock == 0)
        {
            m_Context.error("[nvrhi] Unsupported Metal staging texture description.");
            return nullptr;
        }

        auto* staging = new StagingTexture();
        staging->desc = d;
        staging->cpuAccess = cpuAccess;
        staging->rowPitch = align_up(NSUInteger(d.width) * formatInfo.bytesPerBlock, 256u);
        staging->imageBytes = staging->rowPitch * NSUInteger(d.height);
        staging->buffer = [m_Context.device newBufferWithLength:staging->imageBytes options:MTLResourceStorageModeShared];

        if (!staging->buffer)
        {
            delete staging;
            m_Context.error("[nvrhi] Failed to create Metal staging buffer.");
            return nullptr;
        }

        return StagingTextureHandle::Create(staging);
    }

    void* Device::mapStagingTexture(IStagingTexture* tex, const TextureSlice& slice, CpuAccessMode cpuAccess, size_t* outRowPitch)
    {
        auto* staging = static_cast<StagingTexture*>(tex);
        const TextureSlice resolved = staging ? slice.resolve(staging->desc) : TextureSlice{};
        if (!staging || !staging->buffer || !outRowPitch ||
            cpuAccess != staging->cpuAccess ||
            (cpuAccess != CpuAccessMode::Read && cpuAccess != CpuAccessMode::Write) ||
            resolved.arraySlice != 0 || resolved.mipLevel != 0 ||
            resolved.x != 0 || resolved.y != 0 || resolved.z != 0)
        {
            return nullptr;
        }

        *outRowPitch = staging->rowPitch;
        return [staging->buffer contents];
    }

    void Device::unmapStagingTexture(IStagingTexture* tex)
    {
        (void)tex;
        // MTLStorageModeShared requires no explicit unmap operation.
    }

    void Device::getTextureTiling(ITexture* texture, uint32_t* numTiles, PackedMipDesc* desc, TileShape* tileShape, uint32_t* subresourceTilingsNum, SubresourceTiling* subresourceTilings)
    {
        (void)texture;
        (void)numTiles;
        (void)desc;
        (void)tileShape;
        (void)subresourceTilingsNum;
        (void)subresourceTilings;

        utils::NotSupported();
    }

    void Device::updateTextureTileMappings(ITexture* texture, const TextureTilesMapping* tileMappings, uint32_t numTileMappings, CommandQueue executionQueue)
    {
        (void)texture; (void)tileMappings; (void)numTileMappings; (void)executionQueue;
        utils::NotSupported();
    }

    SamplerFeedbackTextureHandle Device::createSamplerFeedbackTexture(ITexture* pairedTexture, const SamplerFeedbackTextureDesc& desc)
    {
        (void)pairedTexture;
        (void)desc;

        utils::NotSupported();
        return nullptr;
    }

    SamplerFeedbackTextureHandle Device::createSamplerFeedbackForNativeTexture(ObjectType objectType, Object texture, ITexture* pairedTexture)
    {
        (void)objectType;
        (void)texture;
        (void)pairedTexture;

        utils::NotSupported();
        return nullptr;
    }

    void* Device::mapBuffer(IBuffer* b, CpuAccessMode mapFlags)
    {
        Buffer* buffer = static_cast<Buffer*>(b);
        if (!buffer || !buffer->buffer)
            return nullptr;

        if (mapFlags == CpuAccessMode::None)
        {
            utils::InvalidEnum();
            return nullptr;
        }

        if (buffer->desc.cpuAccess == CpuAccessMode::None)
        {
            m_Context.error("[nvrhi] Cannot map Metal buffer without CPU access.");
            return nullptr;
        }

        if (buffer->desc.cpuAccess != mapFlags)
        {
            m_Context.error("[nvrhi] Metal buffer mapped with incompatible CPU access mode.");
            return nullptr;
        }

        if (buffer->buffer.storageMode == MTLStorageModePrivate)
        {
            m_Context.error("[nvrhi] Cannot map private Metal buffer.");
            return nullptr;
        }

        return [buffer->buffer contents];
    }

    void Device::unmapBuffer(IBuffer* b)
    {
        Buffer* buffer = static_cast<Buffer*>(b);
        if (!buffer || !buffer->buffer)
            return;

        if (buffer->buffer.storageMode == MTLStorageModeManaged &&
            buffer->desc.cpuAccess == CpuAccessMode::Write)
        {
            [buffer->buffer didModifyRange:NSMakeRange(0, NSUInteger(buffer->desc.byteSize))];
        }
    }

    MemoryRequirements Device::getBufferMemoryRequirements(IBuffer* b)
    {
        MemoryRequirements result{};

        Buffer* buffer = static_cast<Buffer*>(b);
        if (!buffer)
            return result;

        const BufferDesc& desc = buffer->desc;
        if (desc.byteSize == 0)
            return result;

        MTLResourceOptions options = convertCpuAccess(desc.cpuAccess);
        MTLSizeAndAlign sizeAndAlign =
            [m_Context.device heapBufferSizeAndAlignWithLength:NSUInteger(desc.byteSize)
                                                    options:options];

        result.size = sizeAndAlign.size;
        result.alignment = sizeAndAlign.align;
        return result;
    }

    bool Device::bindBufferMemory(IBuffer *buffer, IHeap *heap, uint64_t offset)
    {
        (void)buffer;
        (void)heap;
        (void)offset;
        utils::NotSupported();
        return false;
    }

    BufferHandle Device::createHandleForNativeBuffer(ObjectType objectType, Object buffer, const BufferDesc &desc)
    {
        if (!buffer.pointer)
            return nullptr;

        if (objectType != ObjectTypes::MTL3_Buffer)
            return nullptr;

        id<MTLBuffer> mtlBuffer = (__bridge id<MTLBuffer>)buffer.pointer;
        if (!mtlBuffer)
            return nullptr;

        if (desc.byteSize > 0 && desc.byteSize > [mtlBuffer length])
        {
            m_Context.error("[nvrhi] Native Metal buffer is smaller than BufferDesc::byteSize.");
            return nullptr;
        }
        Buffer *result	   = new Buffer();
        result->desc	   = desc;
        result->buffer	   = (__bridge id<MTLBuffer>)buffer.pointer;
        result->ownsBuffer = false;
        return BufferHandle::Create(result);
    }

    ShaderHandle Device::createShaderSpecialization(IShader *baseShader, const ShaderSpecialization *constants,
												uint32_t numConstants)
    {
        (void)constants;
        (void)numConstants;
        utils::NotSupported();
        return baseShader;
    }
    EventQueryHandle Device::createEventQuery()
    {
        return EventQueryHandle::Create(new EventQuery());
    }

    void Device::setEventQuery(IEventQuery* query, CommandQueue queue)
    {
        (void)queue;

        EventQuery* event = static_cast<EventQuery*>(query);
        if (!event || !event->semaphore || !m_Context.commonQueue)
            return;

        if (m_SharedEvent && m_SharedEventListener)
        {
            std::lock_guard<std::mutex> lock(m_QueueMutex);
            // Target the deferred frame command buffer if one is pending present,
            // otherwise the most recently committed command buffer — zero extra CBs.
            const uint64_t target = m_PendingCommitCommandBuffer
                ? (m_SubmittedEventValue + 1)
                : m_SubmittedEventValue;
            event->targetValue.store(target, std::memory_order_release);
            event->signaled.store(target == 0 || m_SharedEvent.signaledValue >= target,
                std::memory_order_release);
            return;
        }

        event->signaled.store(false, std::memory_order_release);

        event->AddRef();

        id<MTLCommandBuffer> commandBuffer = [m_Context.commonQueue commandBuffer];
        [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer>) {
            event->signaled.store(true, std::memory_order_release);
            dispatch_semaphore_signal(event->semaphore);
            event->Release();
        }];
        [commandBuffer commit];
    }

    bool Device::pollEventQuery(IEventQuery* query)
    {
        EventQuery* event = static_cast<EventQuery*>(query);
        if (!event)
            return false;
        if (event->signaled.load(std::memory_order_acquire))
            return true;
        if (m_SharedEvent)
        {
            const uint64_t target = event->targetValue.load(std::memory_order_acquire);
            if (m_SharedEvent.signaledValue >= target)
            {
                event->signaled.store(true, std::memory_order_release);
                return true;
            }
            return false;
        }
        return false;
    }

    void Device::waitEventQuery(IEventQuery* query)
    {
        EventQuery* event = static_cast<EventQuery*>(query);
        if (!event || !event->semaphore)
            return;

        if (event->signaled.load(std::memory_order_acquire))
            return;

        if (m_SharedEvent && m_SharedEventListener)
        {
            {
                std::lock_guard<std::mutex> lock(m_QueueMutex);
                if (m_PendingCommitCommandBuffer)
                {
                    commitCommandBufferLocked(m_PendingCommitCommandBuffer, nil);
                    m_PendingCommitCommandBuffer = nil;
                }
            }

            const uint64_t target = event->targetValue.load(std::memory_order_acquire);
            if (m_SharedEvent.signaledValue < target)
            {
                while (dispatch_semaphore_wait(event->semaphore, DISPATCH_TIME_NOW) == 0) {}
                dispatch_semaphore_t sem = event->semaphore;
                [m_SharedEvent notifyListener:m_SharedEventListener
                                      atValue:target
                                        block:^(id<MTLSharedEvent>, uint64_t) {
                    dispatch_semaphore_signal(sem);
                }];
                dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            }
            event->signaled.store(true, std::memory_order_release);
            return;
        }

        if (!event->signaled.load(std::memory_order_acquire))
            dispatch_semaphore_wait(event->semaphore, DISPATCH_TIME_FOREVER);

        event->signaled.store(true, std::memory_order_release);
    }

    void Device::resetEventQuery(IEventQuery* query)
    {
        EventQuery* event = static_cast<EventQuery*>(query);
        if (!event || !event->semaphore)
            return;

        while (dispatch_semaphore_wait(event->semaphore, DISPATCH_TIME_NOW) == 0) {}
        event->targetValue.store(0, std::memory_order_release);
        event->signaled.store(false, std::memory_order_release);
    }

    bool Device::queryFeatureSupport(Feature feature, void* pInfo, size_t infoSize)
    {
        (void)pInfo; (void)infoSize;
        switch (feature)
        {
        case Feature::ComputeQueue:
        case Feature::CopyQueue:
        case Feature::ConstantBufferRanges:
            return true;
        default:
            return false;
        }
    }
    MTLPixelFormat convertFormat(nvrhi::Format format)
    {
        switch (format)
        {
        case Format::RGBA8_UNORM:
            return MTLPixelFormatRGBA8Unorm;
        case Format::BGRA8_UNORM:
            return MTLPixelFormatBGRA8Unorm;
        case Format::SRGBA8_UNORM:
            return MTLPixelFormatRGBA8Unorm_sRGB;
        case Format::SBGRA8_UNORM:
            return MTLPixelFormatBGRA8Unorm_sRGB;
        case Format::R8_UNORM:
            return MTLPixelFormatR8Unorm;
        case Format::RG8_UNORM:
            return MTLPixelFormatRG8Unorm;
        case Format::R32_UINT:
            return MTLPixelFormatR32Uint;
        case Format::R16_FLOAT:
            return MTLPixelFormatR16Float;
        case Format::RG16_FLOAT:
            return MTLPixelFormatRG16Float;
        case Format::RGBA16_FLOAT:
            return MTLPixelFormatRGBA16Float;
        case Format::RGBA16_UNORM:
            return MTLPixelFormatRGBA16Unorm;
        case Format::R32_FLOAT:
            return MTLPixelFormatR32Float;
        case Format::RG32_FLOAT:
            return MTLPixelFormatRG32Float;
        case Format::RGBA32_FLOAT:
            return MTLPixelFormatRGBA32Float;
        case Format::BC1_UNORM:
            return MTLPixelFormatBC1_RGBA;
        case Format::BC1_UNORM_SRGB:
            return MTLPixelFormatBC1_RGBA_sRGB;
        case Format::BC2_UNORM:
            return MTLPixelFormatBC2_RGBA;
        case Format::BC2_UNORM_SRGB:
            return MTLPixelFormatBC2_RGBA_sRGB;
        case Format::BC3_UNORM:
            return MTLPixelFormatBC3_RGBA;
        case Format::BC3_UNORM_SRGB:
            return MTLPixelFormatBC3_RGBA_sRGB;
        case Format::BC4_UNORM:
            return MTLPixelFormatBC4_RUnorm;
        case Format::BC4_SNORM:
            return MTLPixelFormatBC4_RSnorm;
        case Format::BC5_UNORM:
            return MTLPixelFormatBC5_RGUnorm;
        case Format::BC5_SNORM:
            return MTLPixelFormatBC5_RGSnorm;
        case Format::D32:
            return MTLPixelFormatDepth32Float;
        case Format::D16:
            return MTLPixelFormatDepth16Unorm;
        case Format::D24S8:
            return MTLPixelFormatDepth24Unorm_Stencil8;
        case Format::D32S8:
            return MTLPixelFormatDepth32Float_Stencil8;
        default:
            return MTLPixelFormatInvalid;
        }
    }

    bool Device::replaceTimerPoolLocked(uint32_t poolIndex)
    {
        if (poolIndex >= kTimerPoolCount || !m_Context.device)
            return false;

        id<MTLCounterSet> timestampSet = nil;
        for (id<MTLCounterSet> counterSet in m_Context.device.counterSets)
        {
            if ([counterSet.name isEqualToString:MTLCommonCounterSetTimestamp])
            {
                timestampSet = counterSet;
                break;
            }
        }
        if (!timestampSet)
            return false;

        MTLCounterSampleBufferDescriptor* desc = [[MTLCounterSampleBufferDescriptor alloc] init];
        desc.counterSet = timestampSet;
        desc.storageMode = MTLStorageModeShared;
        desc.sampleCount = kTimerSampleCount;
        desc.label = @"NVRHI timer query pool";
        NSError* error = nil;
        id<MTLCounterSampleBuffer> buffer =
            [m_Context.device newCounterSampleBufferWithDescriptor:desc error:&error];
        if (!buffer)
            return false;

        TimerSamplePool& pool = m_TimerPools[poolIndex];
        pool.buffer = buffer;
        pool.cursor = 0;
        pool.pendingQueries = 0;
        return true;
    }

    bool Device::initializeTimerPoolsLocked()
    {
        if (m_TimerSupportChecked)
            return m_TimerSupported;

        m_TimerSupportChecked = true;
        if (!m_Context.device)
            return false;
        if (@available(macOS 11.0, *))
        {
            if (![m_Context.device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])
                return false;
        }
        else
        {
            return false;
        }

        for (uint32_t i = 0; i < kTimerPoolCount; ++i)
        {
            if (!replaceTimerPoolLocked(i))
            {
                for (TimerSamplePool& pool : m_TimerPools)
                    pool = {};
                return false;
            }
        }

        m_CurrentTimerPool = 0;
        m_TimerSupported = true;
        return true;
    }

    TimerQueryHandle Device::createTimerQuery()
    {
        std::lock_guard<std::mutex> lock(m_TimerMutex);
        if (!initializeTimerPoolsLocked())
            return nullptr;

        return TimerQueryHandle::Create(new TimerQuery());
    }

    bool Device::acquireTimerQuerySamples(TimerQuery* query)
    {
        if (!query)
            return false;

        std::lock_guard<std::mutex> lock(m_TimerMutex);
        if (!initializeTimerPoolsLocked())
            return false;

        // inspired from Tracy's Metal backend, recycle a pool only after every pair
        // from it has been harvested. Individual Metal counter slots cannot be
        // reset, so reusing one before that point corrupts old measurements
        for (uint32_t attempt = 0; attempt < kTimerPoolCount; ++attempt)
        {
            const uint32_t poolIndex = (m_CurrentTimerPool + attempt) % kTimerPoolCount;
            TimerSamplePool& pool = m_TimerPools[poolIndex];
            if (pool.cursor + 2 > kTimerSampleCount)
            {
                if (pool.pendingQueries != 0 || !replaceTimerPoolLocked(poolIndex))
                    continue;
            }

            query->sampleBuffer = pool.buffer;
            query->sampleStart = pool.cursor;
            query->poolIndex = poolIndex;
            query->hasSamples = true;
            pool.cursor += 2;
            ++pool.pendingQueries;
            m_CurrentTimerPool = poolIndex;
            return true;
        }
        return false;
    }

    void Device::releaseTimerQuerySamples(TimerQuery* query)
    {
        if (!query || !query->hasSamples)
            return;

        std::lock_guard<std::mutex> lock(m_TimerMutex);
        if (query->poolIndex < kTimerPoolCount)
        {
            TimerSamplePool& pool = m_TimerPools[query->poolIndex];
            if (pool.pendingQueries > 0)
                --pool.pendingQueries;
        }
        query->hasSamples = false;
        query->sampleBuffer = nil;
        query->sampleStart = 0;
    }

    bool Device::pollTimerQuery(ITimerQuery* query)
    {
        auto* timer = static_cast<TimerQuery*>(query);
        if (!timer)
            return false;
        if (!timer->submitted.load(std::memory_order_acquire))
            return timer->complete.load(std::memory_order_acquire);
        if (!timer->commandBuffer)
            return false;

        const MTLCommandBufferStatus status = timer->commandBuffer.status;
        if (status != MTLCommandBufferStatusCompleted && status != MTLCommandBufferStatusError)
            return false;
        timer->complete.store(true, std::memory_order_release);
        return true;
    }

    float Device::getTimerQueryTime(ITimerQuery* query)
    {
        auto* timer = static_cast<TimerQuery*>(query);
        if (!timer || !timer->sampleBuffer || !timer->complete.load(std::memory_order_acquire))
            return 0.f;

        if (@available(macOS 10.15, *))
        {
            NSData* data = [timer->sampleBuffer resolveCounterRange:NSMakeRange(timer->sampleStart, 2)];
            if (!data || data.length < sizeof(MTLCounterResultTimestamp) * 2)
                return 0.f;
            const auto* samples = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
            if (samples[0].timestamp == MTLCounterErrorValue ||
                samples[1].timestamp == MTLCounterErrorValue ||
                samples[1].timestamp < samples[0].timestamp)
                return 0.f;

            // metal timestamp counter values are in nanoseconds; NVRHI reports seconds.
            timer->time = static_cast<float>(samples[1].timestamp - samples[0].timestamp) * 1.e-9f;
        }
        return timer->time;
    }

    void Device::resetTimerQuery(ITimerQuery* query)
    {
        auto* timer = static_cast<TimerQuery*>(query);
        if (!timer) return;
        releaseTimerQuerySamples(timer);
        timer->active.store(false, std::memory_order_release);
        timer->complete.store(true, std::memory_order_release);
        timer->submitted.store(false, std::memory_order_release);
        timer->commandBuffer = nil;
        timer->attached = false;
        timer->time = 0.f;
    }

    MeshletPipelineHandle Device::createMeshletPipeline(const MeshletPipelineDesc& desc, FramebufferInfo const& fbinfo)
    {
        (void)desc;
        (void)fbinfo;
        return nullptr;
    }

    MeshletPipelineHandle Device::createMeshletPipeline(const MeshletPipelineDesc& desc, IFramebuffer* fb)
    {
        (void)desc;
        (void)fb;
        return nullptr;
    }

    BindingLayoutHandle Device::createBindlessLayout(const BindlessLayoutDesc& desc)
    {
        (void)desc;
        return nullptr;
    }

    DescriptorTableHandle Device::createDescriptorTable(IBindingLayout* layout)
    {
        (void)layout;
        return nullptr;
    }

    void Device::resizeDescriptorTable(IDescriptorTable* descriptorTable, uint32_t newSize, bool keepContents)
    {
        (void)descriptorTable;
        (void)newSize;
        (void)keepContents;
    }

    bool Device::writeDescriptorTable(IDescriptorTable* descriptorTable, const BindingSetItem& item)
    {
        (void)descriptorTable;
        (void)item;
        return false;
    }

    rt::OpacityMicromapHandle Device::createOpacityMicromap(const rt::OpacityMicromapDesc& desc)
    {
        auto* omm = new DummyOpacityMicromap();
        omm->desc = desc;
        return rt::OpacityMicromapHandle::Create(omm);
    }

    rt::AccelStructHandle Device::createAccelStruct(const rt::AccelStructDesc& desc)
    {
        auto* accel = new DummyAccelStruct();
        accel->desc = desc;
        return rt::AccelStructHandle::Create(accel);
    }

    MemoryRequirements Device::getAccelStructMemoryRequirements(rt::IAccelStruct* as)
    {
        (void)as;
        return MemoryRequirements{};
    }

    rt::cluster::OperationSizeInfo Device::getClusterOperationSizeInfo(const rt::cluster::OperationParams& params)
    {
        (void)params;
        return rt::cluster::OperationSizeInfo{};
    }

    bool Device::bindAccelStructMemory(rt::IAccelStruct* as, IHeap* heap, uint64_t offset)
    {
        (void)as;
        (void)heap;
        (void)offset;
        return false;
    }

    nvrhi::CommandListHandle Device::createCommandList(const CommandListParameters& params)
    {
        return nvrhi::CommandListHandle::Create(new CommandList(this, m_Context, params));
    }

    uint64_t Device::executeCommandLists(nvrhi::ICommandList* const* pCommandLists, size_t numCommandLists, CommandQueue executionQueue)
    {
        (void)executionQueue;
        std::lock_guard<std::mutex> lock(m_QueueMutex);
        if (m_PendingCommitCommandBuffer)
        {
            commitCommandBufferLocked(m_PendingCommitCommandBuffer, nil);
            m_PendingCommitCommandBuffer = nil;
        }

        uint64_t lastSerial = m_SubmittedEventValue;
        for (size_t i = 0; i < numCommandLists; ++i)
        {
            auto* cmd = static_cast<CommandList*>(pCommandLists[i]);
            if (!cmd)
                continue;
            id<MTLCommandBuffer> cb = cmd->takePendingCommandBuffer();
            if (!cb)
                continue;

            const bool isLast = (i + 1 == numCommandLists);
            if (isLast && m_DeferNextCommit)
            {
                m_DeferNextCommit = false;
                m_PendingCommitCommandBuffer = cb;
                lastSerial = m_SubmittedEventValue + 1;
            }
            else
            {
                commitCommandBufferLocked(cb, nil);
                lastSerial = m_SubmittedEventValue;
            }
        }
        return lastSerial;
    }

    void Device::queueWaitForCommandList(CommandQueue waitQueue, CommandQueue executionQueue, uint64_t instance)
    {
        (void)waitQueue;
        (void)executionQueue;
        (void)instance;
    }

    CommandListLifetimeTrackerHandle Device::createCommandListLifetimeTracker(CommandQueue executionQueue)
    {
        (void)executionQueue;
        return nullptr;
    }

    FormatSupport Device::queryFormatSupport(Format format)
    {
        if (convertFormat(format) == MTLPixelFormatInvalid)
            return FormatSupport::None;

        const FormatInfo& info = getFormatInfo(format);
        FormatSupport support = FormatSupport::Texture | FormatSupport::ShaderLoad | FormatSupport::ShaderSample;
        if (info.hasDepth || info.hasStencil)
            support = support | FormatSupport::DepthStencil;
        else
            support = support | FormatSupport::RenderTarget | FormatSupport::ShaderUavLoad | FormatSupport::ShaderUavStore;
        return support;
    }

    coopvec::DeviceFeatures Device::queryCoopVecFeatures()
    {
        return coopvec::DeviceFeatures{};
    }

    coopvec::MatMulFormatSupport Device::queryCoopVecMatMulFormatSupport(const coopvec::MatMulFormatCombo& combination)
    {
        (void)combination;
        return coopvec::MatMulFormatSupport{};
    }

    coopvec::TrainingFormatSupport Device::queryCoopVecTrainingFormatSupport(coopvec::DataType componentType)
    {
        (void)componentType;
        return coopvec::TrainingFormatSupport{};
    }

    size_t Device::getCoopVecMatrixSize(coopvec::DataType type, coopvec::MatrixLayout layout, int rows, int columns)
    {
        (void)type;
        (void)layout;
        (void)rows;
        (void)columns;
        return 0;
    }
}
