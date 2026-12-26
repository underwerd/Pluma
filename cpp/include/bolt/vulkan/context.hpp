// Core Vulkan 1.3 headless compute + graphics + ray-query context, resource wrappers,
// SPIR-V loader, pipeline helpers, and hardware GPU timestamp profiler.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <vulkan/vulkan.h>

namespace bolt::vk {

    // Throw std::runtime_error with file/line/result code on Vulkan failure.
    void check_vk(VkResult result, const char* expr, const char* file, int line);
#define BOLT_VK_CHECK(expr) ::bolt::vk::check_vk((expr), #expr, __FILE__, __LINE__)

    struct DeviceFeatures {
        bool ray_query = false;
        bool acceleration_structure = false;
        bool buffer_device_address = false;
        bool descriptor_indexing = false;
        bool cooperative_matrix = false;
        bool shader_atomic_float = false;
        bool shader_float16 = false;
        bool mesh_shader = false;
        uint32_t subgroup_size = 32;
        float timestamp_period_ns = 1.0f;
        uint64_t device_local_vram_bytes = 0;
        std::string device_name;
        std::string driver_info;
        uint32_t api_version = 0;
    };

    struct ContextConfig {
        // Explicit physical device index (-1 = pick discrete GPU, preferring least-loaded or GPU 0).
        int device_index = -1;
        bool enable_validation = false;
        bool request_optional_extensions = true;
        bool request_async_compute = false;
        bool request_shader_clock = false;
    };

    struct GpuBuffer {
        VkBuffer handle = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        VkDeviceAddress address = 0;
        void* mapped = nullptr;

        explicit operator bool() const { return handle != VK_NULL_HANDLE; }
    };

    struct GpuImage {
        VkImage handle = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkFormat format = VK_FORMAT_UNDEFINED;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t layers = 1;

        explicit operator bool() const { return handle != VK_NULL_HANDLE; }
    };

    struct AccelerationStructure {
        VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
        GpuBuffer buffer{};
        VkDeviceAddress address = 0;

        explicit operator bool() const { return handle != VK_NULL_HANDLE; }
    };

    struct TimestampScope {
        std::string name;
        double milliseconds = 0.0;
    };

    // Hardware GPU timestamp profiler backed by a VkQueryPool.
    class TimestampProfiler {
    public:
        TimestampProfiler() = default;
        TimestampProfiler(VkDevice device, float period_ns, uint32_t max_scopes = 128);
        ~TimestampProfiler();
        TimestampProfiler(const TimestampProfiler&) = delete;
        TimestampProfiler& operator=(const TimestampProfiler&) = delete;
        TimestampProfiler(TimestampProfiler&& other) noexcept;
        TimestampProfiler& operator=(TimestampProfiler&& other) noexcept;

        void reset(VkCommandBuffer cmd);
        uint32_t begin(VkCommandBuffer cmd, const std::string& name,
                       VkPipelineStageFlagBits stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        void end(VkCommandBuffer cmd, uint32_t scope_id,
                 VkPipelineStageFlagBits stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        std::vector<TimestampScope> resolve() const;

    private:
        void destroy();
        VkDevice device_ = VK_NULL_HANDLE;
        VkQueryPool pool_ = VK_NULL_HANDLE;
        float period_ns_ = 1.0f;
        uint32_t max_scopes_ = 0;
        std::vector<std::string> names_;
    };

    struct ComputePipeline {
        VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkDescriptorPool desc_pool = VK_NULL_HANDLE;
        VkDescriptorSet desc_set = VK_NULL_HANDLE;
    };

    class VkContext {
    public:
        explicit VkContext(const ContextConfig& config = {});
        ~VkContext();
        VkContext(const VkContext&) = delete;
        VkContext& operator=(const VkContext&) = delete;

        VkInstance instance() const { return instance_; }
        VkPhysicalDevice physical_device() const { return physical_device_; }
        VkDevice device() const { return device_; }
        VkQueue queue() const { return queue_; }
        uint32_t queue_family() const { return queue_family_; }
        // Optional independent queue. Callers own its command pool and resource transfers.
        VkQueue async_queue() const { return async_queue_; }
        uint32_t async_queue_family() const { return async_queue_family_; }
        // Use existing single-queue executors on the secondary queue with a separate
        // pool. The parent context must outlive the view and all its submissions.
        VkContext async_context() const;
        // Device-scope clock (clockRealtimeEXT). Subgroup-only clocks do not qualify.
        bool has_shader_clock() const { return shader_clock_; }
        VkCommandPool command_pool() const { return command_pool_; }
        const DeviceFeatures& features() const { return features_; }

        // Loaded KHR function pointers for acceleration structures and BDA.
        PFN_vkGetBufferDeviceAddress pfn_get_buffer_device_address = nullptr;
        PFN_vkCreateAccelerationStructureKHR pfn_create_as = nullptr;
        PFN_vkDestroyAccelerationStructureKHR pfn_destroy_as = nullptr;
        PFN_vkGetAccelerationStructureBuildSizesKHR pfn_get_as_build_sizes = nullptr;
        PFN_vkCmdBuildAccelerationStructuresKHR pfn_cmd_build_as = nullptr;
        PFN_vkGetAccelerationStructureDeviceAddressKHR pfn_get_as_device_address = nullptr;

        uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags props) const;

        // Buffer creation and transfer helpers.
        GpuBuffer create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                                bool need_address = false) const;
        void destroy_buffer(GpuBuffer& buf) const;
        void upload_buffer(const GpuBuffer& dst, const void* src, VkDeviceSize size, VkDeviceSize offset = 0) const;
        void download_buffer(const GpuBuffer& src, void* dst, VkDeviceSize size, VkDeviceSize offset = 0) const;

        // Convenience: create DEVICE_LOCAL buffer and upload data via staging buffer (size >= 16 bytes safe).
        GpuBuffer create_device_buffer_from_data(const void* data, VkDeviceSize size, VkBufferUsageFlags usage,
                                                 bool need_address = false) const;
        template <typename T>
        GpuBuffer create_device_buffer(const std::vector<T>& vec, VkBufferUsageFlags usage,
                                       bool need_address = false) const {
            if (vec.empty()) {
                uint64_t zero[2] = {0, 0};
                return create_device_buffer_from_data(zero, sizeof(zero), usage, need_address);
            }
            return create_device_buffer_from_data(vec.data(), sizeof(T) * vec.size(), usage, need_address);
        }

        // Image creation / destruction helpers.
        GpuImage create_image_2d(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage,
                                 VkImageAspectFlags aspect, uint32_t layers = 1) const;
        void destroy_image(GpuImage& img) const;
        void destroy_as(AccelerationStructure& as) const;

        // Command execution helpers.
        void immediate_submit(const std::function<void(VkCommandBuffer)>& record) const;
        TimestampProfiler create_profiler(uint32_t max_scopes = 128) const;

        // Shader & simple compute pipeline helpers.
        VkShaderModule load_shader_module(const std::string& spv_path) const;
        ComputePipeline create_compute_pipeline(const std::string& spv_path,
                                                const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                                                uint32_t push_constant_size = 0,
                                                const VkSpecializationInfo* spec_info = nullptr) const;
        void destroy_compute_pipeline(ComputePipeline& pipe) const;

        // Resolve compiled SPIR-V path inside BOLT_VK_SHADER_DIR.
        static std::string shader_path(const std::string& spv_filename);

    private:
        struct AsyncView {};
        VkContext(const VkContext& parent, AsyncView);
        bool owns_device_ = true;
        VkInstance instance_ = VK_NULL_HANDLE;
        VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
        VkDevice device_ = VK_NULL_HANDLE;
        VkQueue queue_ = VK_NULL_HANDLE;
        uint32_t queue_family_ = 0;
        VkQueue async_queue_ = VK_NULL_HANDLE;
        uint32_t async_queue_family_ = VK_QUEUE_FAMILY_IGNORED;
        bool shader_clock_ = false;
        VkCommandPool command_pool_ = VK_NULL_HANDLE;
        DeviceFeatures features_{};
    };

}  // namespace bolt::vk
