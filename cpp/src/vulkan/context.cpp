#include "bolt/vulkan/context.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

namespace bolt::vk {

    namespace {

        // Ensure VK_ICD_FILENAMES does not point to a stale/nonexistent JSON file (common on dual-host setups).
        void sanitize_icd_env() {
            const char* env_icd = std::getenv("VK_ICD_FILENAMES");
            if (env_icd != nullptr && env_icd[0] != '\0') {
                std::error_code ec;
                if (std::filesystem::exists(env_icd, ec)) {
                    return;
                }
            }
            const char* candidates[] = {
                "/etc/vulkan/icd.d/nvidia_icd.json",
                "/usr/share/vulkan/icd.d/nvidia_icd.json",
            };
            for (const char* path : candidates) {
                std::error_code ec;
                if (std::filesystem::exists(path, ec)) {
                    setenv("VK_ICD_FILENAMES", path, 1);
                    return;
                }
            }
        }

        bool has_ext(const std::vector<VkExtensionProperties>& exts, const char* name) {
            return std::any_of(exts.begin(), exts.end(),
                               [name](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; });
        }

    }  // namespace

    void check_vk(VkResult result, const char* expr, const char* file, int line) {
        if (result == VK_SUCCESS) {
            return;
        }
        std::ostringstream oss;
        oss << "Vulkan error " << static_cast<int>(result) << " at " << file << ":" << line << " (" << expr << ")";
        throw std::runtime_error(oss.str());
    }

    // ---- TimestampProfiler -----------------------------------------------------------------------------------------

    TimestampProfiler::TimestampProfiler(VkDevice device, float period_ns, uint32_t max_scopes)
        : device_(device), period_ns_(period_ns), max_scopes_(max_scopes) {
        if (device_ == VK_NULL_HANDLE || max_scopes_ == 0) {
            return;
        }
        VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        ci.queryCount = max_scopes_ * 2;
        BOLT_VK_CHECK(vkCreateQueryPool(device_, &ci, nullptr, &pool_));
    }

    TimestampProfiler::~TimestampProfiler() {
        destroy();
    }

    TimestampProfiler::TimestampProfiler(TimestampProfiler&& other) noexcept
        : device_(other.device_), pool_(other.pool_), period_ns_(other.period_ns_), max_scopes_(other.max_scopes_),
          names_(std::move(other.names_)) {
        other.device_ = VK_NULL_HANDLE;
        other.pool_ = VK_NULL_HANDLE;
    }

    TimestampProfiler& TimestampProfiler::operator=(TimestampProfiler&& other) noexcept {
        if (this != &other) {
            destroy();
            device_ = other.device_;
            pool_ = other.pool_;
            period_ns_ = other.period_ns_;
            max_scopes_ = other.max_scopes_;
            names_ = std::move(other.names_);
            other.device_ = VK_NULL_HANDLE;
            other.pool_ = VK_NULL_HANDLE;
        }
        return *this;
    }

    void TimestampProfiler::destroy() {
        if (device_ != VK_NULL_HANDLE && pool_ != VK_NULL_HANDLE) {
            vkDestroyQueryPool(device_, pool_, nullptr);
        }
        pool_ = VK_NULL_HANDLE;
        device_ = VK_NULL_HANDLE;
    }

    void TimestampProfiler::reset(VkCommandBuffer cmd) {
        names_.clear();
        if (pool_ != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(cmd, pool_, 0, max_scopes_ * 2);
        }
    }

    uint32_t TimestampProfiler::begin(VkCommandBuffer cmd, const std::string& name, VkPipelineStageFlagBits stage) {
        const uint32_t id = static_cast<uint32_t>(names_.size());
        if (id >= max_scopes_) {
            throw std::runtime_error("TimestampProfiler: exceeded max_scopes");
        }
        names_.push_back(name);
        vkCmdWriteTimestamp(cmd, stage, pool_, id * 2);
        return id;
    }

    void TimestampProfiler::end(VkCommandBuffer cmd, uint32_t scope_id, VkPipelineStageFlagBits stage) {
        if (scope_id >= names_.size()) {
            throw std::runtime_error("TimestampProfiler: invalid scope_id");
        }
        vkCmdWriteTimestamp(cmd, stage, pool_, scope_id * 2 + 1);
    }

    std::vector<TimestampScope> TimestampProfiler::resolve() const {
        std::vector<TimestampScope> out;
        if (names_.empty() || pool_ == VK_NULL_HANDLE) {
            return out;
        }
        const uint32_t count = static_cast<uint32_t>(names_.size()) * 2;
        std::vector<uint64_t> ticks(count, 0);
        BOLT_VK_CHECK(vkGetQueryPoolResults(device_, pool_, 0, count, sizeof(uint64_t) * count, ticks.data(),
                                            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        out.reserve(names_.size());
        for (size_t i = 0; i < names_.size(); ++i) {
            const uint64_t t0 = ticks[i * 2];
            const uint64_t t1 = ticks[i * 2 + 1];
            const double ms = (t1 >= t0) ? static_cast<double>(t1 - t0) * static_cast<double>(period_ns_) * 1e-6 : 0.0;
            out.push_back({names_[i], ms});
        }
        return out;
    }

    // ---- VkContext -------------------------------------------------------------------------------------------------

    VkContext::VkContext(const ContextConfig& config) {
        sanitize_icd_env();

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "VK_PLUMA";
        app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
        app.pEngineName = "Pluma-Vulkan";
        app.engineVersion = VK_MAKE_VERSION(0, 1, 0);
        app.apiVersion = VK_API_VERSION_1_3;

        std::vector<const char*> layers;
        if (config.enable_validation) {
            layers.push_back("VK_LAYER_KHRONOS_validation");
        }

        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        ici.enabledLayerCount = static_cast<uint32_t>(layers.size());
        ici.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();
        BOLT_VK_CHECK(vkCreateInstance(&ici, nullptr, &instance_));

        uint32_t gpu_count = 0;
        BOLT_VK_CHECK(vkEnumeratePhysicalDevices(instance_, &gpu_count, nullptr));
        if (gpu_count == 0) {
            throw std::runtime_error("VkContext: no Vulkan physical devices found");
        }
        std::vector<VkPhysicalDevice> gpus(gpu_count);
        BOLT_VK_CHECK(vkEnumeratePhysicalDevices(instance_, &gpu_count, gpus.data()));

        if (config.device_index >= 0) {
            if (static_cast<uint32_t>(config.device_index) >= gpu_count) {
                throw std::runtime_error("VkContext: device_index out of range");
            }
            physical_device_ = gpus[static_cast<size_t>(config.device_index)];
        } else {
            physical_device_ = gpus[0];
            for (VkPhysicalDevice d : gpus) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(d, &props);
                if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                    physical_device_ = d;
                    break;
                }
            }
        }

        // Query device properties, subgroup, driver info, memory.
        VkPhysicalDeviceSubgroupProperties subgroup_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceDriverProperties driver_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        driver_props.pNext = &subgroup_props;
        VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props2.pNext = &driver_props;
        vkGetPhysicalDeviceProperties2(physical_device_, &props2);

        features_.device_name = props2.properties.deviceName;
        features_.driver_info = driver_props.driverInfo;
        features_.api_version = props2.properties.apiVersion;
        features_.timestamp_period_ns = props2.properties.limits.timestampPeriod;
        features_.subgroup_size = subgroup_props.subgroupSize;

        VkPhysicalDeviceMemoryProperties mem_props{};
        vkGetPhysicalDeviceMemoryProperties(physical_device_, &mem_props);
        for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
            if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                features_.device_local_vram_bytes += mem_props.memoryHeaps[i].size;
            }
        }

        // Select a queue family supporting Graphics + Compute + Transfer.
        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qf_count, qfs.data());
        bool found_qf = false;
        for (uint32_t i = 0; i < qf_count; ++i) {
            const VkQueueFlags want = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
            if ((qfs[i].queueFlags & want) == want) {
                queue_family_ = i;
                found_qf = true;
                break;
            }
        }
        if (!found_qf) {
            throw std::runtime_error("VkContext: no combined Graphics+Compute+Transfer queue family");
        }

        // Inspect available device extensions.
        uint32_t ext_count = 0;
        BOLT_VK_CHECK(vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &ext_count, nullptr));
        std::vector<VkExtensionProperties> avail_exts(ext_count);
        BOLT_VK_CHECK(vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &ext_count, avail_exts.data()));

        std::vector<const char*> enabled_exts;
        auto try_enable = [&](const char* ext, bool required, bool* flag) {
            if (has_ext(avail_exts, ext)) {
                enabled_exts.push_back(ext);
                if (flag) {
                    *flag = true;
                }
            } else if (required) {
                throw std::runtime_error(std::string("VkContext: required extension missing: ") + ext);
            }
        };

        // Core Baseline extensions (Vulkan 1.3 + RayQuery + AS + BDA + DescriptorIndexing).
        bool deferred_host_ops = false;
        try_enable(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME, true, &deferred_host_ops);
        try_enable(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, true, &features_.acceleration_structure);
        try_enable(VK_KHR_RAY_QUERY_EXTENSION_NAME, true, &features_.ray_query);
        features_.buffer_device_address = true;
        features_.descriptor_indexing = true;

        if (config.request_optional_extensions) {
            try_enable(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME, false, &features_.shader_atomic_float);
            try_enable(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, false, &features_.cooperative_matrix);
            try_enable(VK_EXT_MESH_SHADER_EXTENSION_NAME, false, &features_.mesh_shader);
        }

        // Feature chain for Vulkan 1.3 + AS + RayQuery + BDA + DescriptorIndexing + Int64.
        VkPhysicalDeviceVulkan12Features feat12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan13Features feat13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        VkPhysicalDeviceRayQueryFeaturesKHR rq_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic_float_feat{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopmat_feat{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};

        void* next_ptr = &feat12;
        feat12.pNext = &feat13;
        feat13.pNext = &as_feat;
        as_feat.pNext = &rq_feat;
        void** tail = &rq_feat.pNext;
        VkPhysicalDeviceShaderClockFeaturesKHR clock_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
        if (config.request_shader_clock && has_ext(avail_exts, VK_KHR_SHADER_CLOCK_EXTENSION_NAME)) {
            *tail = &clock_feat;
            tail = &clock_feat.pNext;
        }
        if (features_.shader_atomic_float) {
            *tail = &atomic_float_feat;
            tail = &atomic_float_feat.pNext;
        }
        if (features_.cooperative_matrix) {
            *tail = &coopmat_feat;
            tail = &coopmat_feat.pNext;
        }

        VkPhysicalDeviceFeatures2 queried_feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        queried_feats.pNext = next_ptr;
        vkGetPhysicalDeviceFeatures2(physical_device_, &queried_feats);

        features_.shader_float16 = (feat12.shaderFloat16 == VK_TRUE);
        if (!as_feat.accelerationStructure || !rq_feat.rayQuery || !feat12.bufferDeviceAddress) {
            throw std::runtime_error("VkContext: device lacks required AS / rayQuery / bufferDeviceAddress features");
        }

        // Enable only the specific features we rely on (clean & predictable).
        VkPhysicalDeviceFeatures2 enable_feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        enable_feats.features.shaderInt64 = queried_feats.features.shaderInt64;
        enable_feats.features.shaderFloat64 = queried_feats.features.shaderFloat64;

        VkPhysicalDeviceVulkan12Features en12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        en12.bufferDeviceAddress = VK_TRUE;
        en12.descriptorIndexing = VK_TRUE;
        en12.runtimeDescriptorArray = feat12.runtimeDescriptorArray;
        en12.shaderSampledImageArrayNonUniformIndexing = feat12.shaderSampledImageArrayNonUniformIndexing;
        en12.shaderStorageBufferArrayNonUniformIndexing = feat12.shaderStorageBufferArrayNonUniformIndexing;
        en12.shaderFloat16 = feat12.shaderFloat16;
        en12.shaderInt8 = feat12.shaderInt8;
        en12.scalarBlockLayout = feat12.scalarBlockLayout;

        VkPhysicalDeviceVulkan13Features en13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        en13.synchronization2 = feat13.synchronization2;
        en13.maintenance4 = feat13.maintenance4;

        VkPhysicalDeviceAccelerationStructureFeaturesKHR en_as{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        en_as.accelerationStructure = VK_TRUE;

        VkPhysicalDeviceRayQueryFeaturesKHR en_rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        en_rq.rayQuery = VK_TRUE;

        VkPhysicalDeviceShaderAtomicFloatFeaturesEXT en_af{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
        en_af.shaderBufferFloat32AtomicAdd = atomic_float_feat.shaderBufferFloat32AtomicAdd;
        en_af.shaderSharedFloat32AtomicAdd = atomic_float_feat.shaderSharedFloat32AtomicAdd;

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_cm{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        en_cm.cooperativeMatrix = coopmat_feat.cooperativeMatrix;

        enable_feats.pNext = &en12;
        en12.pNext = &en13;
        en13.pNext = &en_as;
        en_as.pNext = &en_rq;
        void** en_tail = &en_rq.pNext;
        if (clock_feat.shaderDeviceClock) {
            enabled_exts.push_back(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
            shader_clock_ = true;
            clock_feat.shaderSubgroupClock = VK_FALSE;
            clock_feat.pNext = nullptr;
            *en_tail = &clock_feat;
            en_tail = &clock_feat.pNext;
        }
        if (features_.shader_atomic_float) {
            *en_tail = &en_af;
            en_tail = &en_af.pNext;
        }
        if (features_.cooperative_matrix) {
            *en_tail = &en_cm;
            en_tail = &en_cm.pNext;
        }

        const float priorities[] = {1.0f, 1.0f};
        VkDeviceQueueCreateInfo queues[2]{};
        queues[0].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queues[0].queueFamilyIndex = queue_family_;
        queues[0].queueCount = 1;
        queues[0].pQueuePriorities = priorities;
        uint32_t family_count = 1;
        if (config.request_async_compute) {
            for (uint32_t i = 0; i < qf_count; ++i) {
                const auto flags = qfs[i].queueFlags;
                if ((flags & VK_QUEUE_COMPUTE_BIT) && !(flags & VK_QUEUE_GRAPHICS_BIT)) {
                    async_queue_family_ = i;
                    queues[1] = queues[0];
                    queues[1].queueFamilyIndex = i;
                    family_count = 2;
                    break;
                }
            }
            if (family_count == 1 && qfs[queue_family_].queueCount >= 2) {
                async_queue_family_ = queue_family_;
                queues[0].queueCount = 2;
            }
        }

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &enable_feats;
        dci.queueCreateInfoCount = family_count;
        dci.pQueueCreateInfos = queues;
        dci.enabledExtensionCount = static_cast<uint32_t>(enabled_exts.size());
        dci.ppEnabledExtensionNames = enabled_exts.data();
        BOLT_VK_CHECK(vkCreateDevice(physical_device_, &dci, nullptr, &device_));

        vkGetDeviceQueue(device_, queue_family_, 0, &queue_);
        if (async_queue_family_ != VK_QUEUE_FAMILY_IGNORED) {
            vkGetDeviceQueue(device_, async_queue_family_, async_queue_family_ == queue_family_ ? 1 : 0, &async_queue_);
        }

        // Load KHR device function pointers.
        pfn_get_buffer_device_address =
            reinterpret_cast<PFN_vkGetBufferDeviceAddress>(vkGetDeviceProcAddr(device_, "vkGetBufferDeviceAddress"));
        pfn_create_as = reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(
            vkGetDeviceProcAddr(device_, "vkCreateAccelerationStructureKHR"));
        pfn_destroy_as = reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(
            vkGetDeviceProcAddr(device_, "vkDestroyAccelerationStructureKHR"));
        pfn_get_as_build_sizes = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
            vkGetDeviceProcAddr(device_, "vkGetAccelerationStructureBuildSizesKHR"));
        pfn_cmd_build_as = reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(
            vkGetDeviceProcAddr(device_, "vkCmdBuildAccelerationStructuresKHR"));
        pfn_get_as_device_address = reinterpret_cast<PFN_vkGetAccelerationStructureDeviceAddressKHR>(
            vkGetDeviceProcAddr(device_, "vkGetAccelerationStructureDeviceAddressKHR"));

        if (!pfn_get_buffer_device_address || !pfn_create_as || !pfn_destroy_as || !pfn_get_as_build_sizes ||
            !pfn_cmd_build_as || !pfn_get_as_device_address) {
            throw std::runtime_error("VkContext: failed to load KHR acceleration structure function pointers");
        }

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family_;
        BOLT_VK_CHECK(vkCreateCommandPool(device_, &cpci, nullptr, &command_pool_));
    }

    VkContext VkContext::async_context() const {
        if (!async_queue_) {
            throw std::runtime_error("VkContext: secondary compute queue unavailable");
        }
        return VkContext(*this, AsyncView{});
    }

    VkContext::VkContext(const VkContext& parent, AsyncView)
        : pfn_get_buffer_device_address(parent.pfn_get_buffer_device_address), pfn_create_as(parent.pfn_create_as),
          pfn_destroy_as(parent.pfn_destroy_as), pfn_get_as_build_sizes(parent.pfn_get_as_build_sizes),
          pfn_cmd_build_as(parent.pfn_cmd_build_as), pfn_get_as_device_address(parent.pfn_get_as_device_address),
          owns_device_(false), instance_(parent.instance_), physical_device_(parent.physical_device_),
          device_(parent.device_), queue_(parent.async_queue_), queue_family_(parent.async_queue_family_),
          shader_clock_(parent.shader_clock_), features_(parent.features_) {
        VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool.queueFamilyIndex = queue_family_;
        BOLT_VK_CHECK(vkCreateCommandPool(device_, &pool, nullptr, &command_pool_));
    }

    VkContext::~VkContext() {
        if (!owns_device_) {
            vkQueueWaitIdle(queue_);
            vkDestroyCommandPool(device_, command_pool_, nullptr);
            return;
        }
        if (device_ != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device_);
            if (command_pool_ != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device_, command_pool_, nullptr);
            }
            vkDestroyDevice(device_, nullptr);
        }
        if (instance_ != VK_NULL_HANDLE) {
            vkDestroyInstance(instance_, nullptr);
        }
    }

    uint32_t VkContext::find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags props) const {
        VkPhysicalDeviceMemoryProperties mem_props{};
        vkGetPhysicalDeviceMemoryProperties(physical_device_, &mem_props);
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & props) == props) {
                return i;
            }
        }
        throw std::runtime_error("VkContext: failed to find suitable Vulkan memory type");
    }

    GpuBuffer VkContext::create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                                       bool need_address) const {
        GpuBuffer buf;
        buf.size = std::max<VkDeviceSize>(size, 16);
        if (need_address) {
            usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        }
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = buf.size;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        BOLT_VK_CHECK(vkCreateBuffer(device_, &bci, nullptr, &buf.handle));

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, buf.handle, &req);

        VkMemoryAllocateFlagsInfo flags_info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.pNext = need_address ? &flags_info : nullptr;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, props);
        BOLT_VK_CHECK(vkAllocateMemory(device_, &mai, nullptr, &buf.memory));
        BOLT_VK_CHECK(vkBindBufferMemory(device_, buf.handle, buf.memory, 0));

        if ((props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
            BOLT_VK_CHECK(vkMapMemory(device_, buf.memory, 0, buf.size, 0, &buf.mapped));
        }
        if (need_address) {
            VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            bdai.buffer = buf.handle;
            buf.address = pfn_get_buffer_device_address(device_, &bdai);
        }
        return buf;
    }

    void VkContext::destroy_buffer(GpuBuffer& buf) const {
        if (buf.mapped != nullptr && buf.memory != VK_NULL_HANDLE) {
            vkUnmapMemory(device_, buf.memory);
            buf.mapped = nullptr;
        }
        if (buf.handle != VK_NULL_HANDLE) {
            vkDestroyBuffer(device_, buf.handle, nullptr);
            buf.handle = VK_NULL_HANDLE;
        }
        if (buf.memory != VK_NULL_HANDLE) {
            vkFreeMemory(device_, buf.memory, nullptr);
            buf.memory = VK_NULL_HANDLE;
        }
        buf.size = 0;
        buf.address = 0;
    }

    void VkContext::upload_buffer(const GpuBuffer& dst, const void* src, VkDeviceSize size, VkDeviceSize offset) const {
        if (size == 0) {
            return;
        }
        if (dst.mapped != nullptr) {
            std::memcpy(static_cast<char*>(dst.mapped) + offset, src, static_cast<size_t>(size));
            return;
        }
        GpuBuffer staging = create_buffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        std::memcpy(staging.mapped, src, static_cast<size_t>(size));
        immediate_submit([&](VkCommandBuffer cmd) {
            VkBufferCopy copy{0, offset, size};
            vkCmdCopyBuffer(cmd, staging.handle, dst.handle, 1, &copy);
        });
        destroy_buffer(staging);
    }

    void VkContext::download_buffer(const GpuBuffer& src, void* dst, VkDeviceSize size, VkDeviceSize offset) const {
        if (size == 0) {
            return;
        }
        if (src.mapped != nullptr) {
            std::memcpy(dst, static_cast<const char*>(src.mapped) + offset, static_cast<size_t>(size));
            return;
        }
        GpuBuffer staging = create_buffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        immediate_submit([&](VkCommandBuffer cmd) {
            VkBufferCopy copy{offset, 0, size};
            vkCmdCopyBuffer(cmd, src.handle, staging.handle, 1, &copy);
        });
        std::memcpy(dst, staging.mapped, static_cast<size_t>(size));
        destroy_buffer(staging);
    }

    GpuBuffer VkContext::create_device_buffer_from_data(const void* data, VkDeviceSize size, VkBufferUsageFlags usage,
                                                        bool need_address) const {
        const VkDeviceSize alloc_size = std::max<VkDeviceSize>(size, 16);
        GpuBuffer buf = create_buffer(alloc_size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, need_address);
        if (data != nullptr && size > 0) {
            upload_buffer(buf, data, size, 0);
        }
        return buf;
    }

    GpuImage VkContext::create_image_2d(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage,
                                        VkImageAspectFlags aspect, uint32_t layers) const {
        GpuImage img;
        img.format = format;
        img.width = width;
        img.height = height;
        img.layers = layers;

        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = format;
        ici.extent = {width, height, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = layers;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = usage;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        BOLT_VK_CHECK(vkCreateImage(device_, &ici, nullptr, &img.handle));

        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(device_, img.handle, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        BOLT_VK_CHECK(vkAllocateMemory(device_, &mai, nullptr, &img.memory));
        BOLT_VK_CHECK(vkBindImageMemory(device_, img.handle, img.memory, 0));

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = img.handle;
        ivci.viewType = (layers > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = format;
        ivci.subresourceRange.aspectMask = aspect;
        ivci.subresourceRange.baseMipLevel = 0;
        ivci.subresourceRange.levelCount = 1;
        ivci.subresourceRange.baseArrayLayer = 0;
        ivci.subresourceRange.layerCount = layers;
        BOLT_VK_CHECK(vkCreateImageView(device_, &ivci, nullptr, &img.view));
        return img;
    }

    void VkContext::destroy_image(GpuImage& img) const {
        if (img.view != VK_NULL_HANDLE) {
            vkDestroyImageView(device_, img.view, nullptr);
            img.view = VK_NULL_HANDLE;
        }
        if (img.handle != VK_NULL_HANDLE) {
            vkDestroyImage(device_, img.handle, nullptr);
            img.handle = VK_NULL_HANDLE;
        }
        if (img.memory != VK_NULL_HANDLE) {
            vkFreeMemory(device_, img.memory, nullptr);
            img.memory = VK_NULL_HANDLE;
        }
        img.width = img.height = 0;
    }

    void VkContext::destroy_as(AccelerationStructure& as) const {
        if (as.handle != VK_NULL_HANDLE) {
            pfn_destroy_as(device_, as.handle, nullptr);
            as.handle = VK_NULL_HANDLE;
        }
        destroy_buffer(as.buffer);
        as.address = 0;
    }

    void VkContext::immediate_submit(const std::function<void(VkCommandBuffer)>& record) const {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = command_pool_;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;

        VkCommandBuffer cmd = VK_NULL_HANDLE;
        BOLT_VK_CHECK(vkAllocateCommandBuffers(device_, &ai, &cmd));

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        BOLT_VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        record(cmd);
        BOLT_VK_CHECK(vkEndCommandBuffer(cmd));

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence fence = VK_NULL_HANDLE;
        BOLT_VK_CHECK(vkCreateFence(device_, &fci, nullptr, &fence));

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        BOLT_VK_CHECK(vkQueueSubmit(queue_, 1, &si, fence));
        BOLT_VK_CHECK(vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX));

        vkDestroyFence(device_, fence, nullptr);
        vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
    }

    TimestampProfiler VkContext::create_profiler(uint32_t max_scopes) const {
        return TimestampProfiler(device_, features_.timestamp_period_ns, max_scopes);
    }

    VkShaderModule VkContext::load_shader_module(const std::string& spv_path) const {
        std::ifstream file(spv_path, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            throw std::runtime_error("VkContext: failed to open SPIR-V file: " + spv_path);
        }
        const std::streamsize size = file.tellg();
        if (size <= 0 || (size % 4) != 0) {
            throw std::runtime_error("VkContext: invalid SPIR-V file size: " + spv_path);
        }
        std::vector<uint32_t> code(static_cast<size_t>(size) / 4);
        file.seekg(0, std::ios::beg);
        if (!file.read(reinterpret_cast<char*>(code.data()), size)) {
            throw std::runtime_error("VkContext: failed to read SPIR-V file: " + spv_path);
        }
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = static_cast<size_t>(size);
        smci.pCode = code.data();
        VkShaderModule mod = VK_NULL_HANDLE;
        BOLT_VK_CHECK(vkCreateShaderModule(device_, &smci, nullptr, &mod));
        return mod;
    }

    ComputePipeline VkContext::create_compute_pipeline(const std::string& spv_path,
                                                       const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                                                       uint32_t push_constant_size,
                                                       const VkSpecializationInfo* spec_info) const {
        ComputePipeline pipe;

        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = static_cast<uint32_t>(bindings.size());
        dslci.pBindings = bindings.empty() ? nullptr : bindings.data();
        BOLT_VK_CHECK(vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &pipe.set_layout));

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = push_constant_size;

        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &pipe.set_layout;
        plci.pushConstantRangeCount = push_constant_size > 0 ? 1u : 0u;
        plci.pPushConstantRanges = push_constant_size > 0 ? &pcr : nullptr;
        BOLT_VK_CHECK(vkCreatePipelineLayout(device_, &plci, nullptr, &pipe.layout));

        VkShaderModule mod = load_shader_module(spv_path);
        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = mod;
        stage.pName = "main";
        stage.pSpecializationInfo = spec_info;

        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = stage;
        cpci.layout = pipe.layout;
        BOLT_VK_CHECK(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe.pipeline));
        vkDestroyShaderModule(device_, mod, nullptr);

        // Allocate one descriptor pool + set matching `bindings`.
        if (!bindings.empty()) {
            std::vector<VkDescriptorPoolSize> pool_sizes;
            for (const auto& b : bindings) {
                auto it = std::find_if(pool_sizes.begin(), pool_sizes.end(),
                                       [&](const VkDescriptorPoolSize& ps) { return ps.type == b.descriptorType; });
                if (it == pool_sizes.end()) {
                    pool_sizes.push_back({b.descriptorType, std::max<uint32_t>(1, b.descriptorCount)});
                } else {
                    it->descriptorCount += std::max<uint32_t>(1, b.descriptorCount);
                }
            }
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            dpci.maxSets = 1;
            dpci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
            dpci.pPoolSizes = pool_sizes.data();
            BOLT_VK_CHECK(vkCreateDescriptorPool(device_, &dpci, nullptr, &pipe.desc_pool));

            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            dsai.descriptorPool = pipe.desc_pool;
            dsai.descriptorSetCount = 1;
            dsai.pSetLayouts = &pipe.set_layout;
            BOLT_VK_CHECK(vkAllocateDescriptorSets(device_, &dsai, &pipe.desc_set));
        }

        return pipe;
    }

    void VkContext::destroy_compute_pipeline(ComputePipeline& pipe) const {
        if (pipe.desc_pool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device_, pipe.desc_pool, nullptr);
            pipe.desc_pool = VK_NULL_HANDLE;
            pipe.desc_set = VK_NULL_HANDLE;
        }
        if (pipe.pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device_, pipe.pipeline, nullptr);
            pipe.pipeline = VK_NULL_HANDLE;
        }
        if (pipe.layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device_, pipe.layout, nullptr);
            pipe.layout = VK_NULL_HANDLE;
        }
        if (pipe.set_layout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device_, pipe.set_layout, nullptr);
            pipe.set_layout = VK_NULL_HANDLE;
        }
    }

    std::string VkContext::shader_path(const std::string& spv_filename) {
        const char* env_dir = std::getenv("BOLT_VK_SHADER_DIR");
        const std::string base = (env_dir && env_dir[0] != '\0') ? std::string(env_dir)
#ifdef BOLT_VK_SHADER_DIR
                                                                 : std::string(BOLT_VK_SHADER_DIR);
#else
                                                                 : std::string(".");
#endif
        return base + "/" + spv_filename;
    }

}  // namespace bolt::vk
