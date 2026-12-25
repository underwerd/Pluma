// M0 Vulkan 1.3 headless compute + ray-query + timestamp smoke probe.
// Usage: vk_probe [--device N]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "bolt/vulkan/context.hpp"

int main(int argc, char** argv) {
    bolt::vk::ContextConfig cfg;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            cfg.device_index = std::atoi(argv[++i]);
        }
    }
    try {
        bolt::vk::VkContext ctx(cfg);
        const auto& f = ctx.features();
        std::printf("VK_PROBE device=\"%s\" driver=\"%s\" api=%u.%u.%u vram=%.2f GiB subgroup=%u tick=%.2f ns\n",
                    f.device_name.c_str(), f.driver_info.c_str(), VK_API_VERSION_MAJOR(f.api_version),
                    VK_API_VERSION_MINOR(f.api_version), VK_API_VERSION_PATCH(f.api_version),
                    static_cast<double>(f.device_local_vram_bytes) / (1024.0 * 1024.0 * 1024.0), f.subgroup_size,
                    f.timestamp_period_ns);
        std::printf("VK_PROBE features: ray_query=%d as=%d bda=%d desc_idx=%d coopmat=%d atomic_f32=%d fp16=%d mesh=%d\n",
                    f.ray_query, f.acceleration_structure, f.buffer_device_address, f.descriptor_indexing,
                    f.cooperative_matrix, f.shader_atomic_float, f.shader_float16, f.mesh_shader);

        constexpr uint32_t N = 1u << 20;
        std::vector<float> h_a(N), h_b(N), h_c(N, 0.0f);
        for (uint32_t i = 0; i < N; ++i) {
            h_a[i] = static_cast<float>(i % 1024) * 0.25f;
            h_b[i] = static_cast<float>((i * 3) % 512) * 0.5f;
        }
        auto d_a = ctx.create_device_buffer(h_a, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        auto d_b = ctx.create_device_buffer(h_b, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        auto d_c = ctx.create_buffer(sizeof(float) * N,
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        std::vector<VkDescriptorSetLayoutBinding> bindings = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        auto pipe = ctx.create_compute_pipeline(bolt::vk::VkContext::shader_path("probe_add.comp.spv"), bindings,
                                                sizeof(uint32_t));

        VkDescriptorBufferInfo bi[3] = {
            {d_a.handle, 0, d_a.size},
            {d_b.handle, 0, d_b.size},
            {d_c.handle, 0, d_c.size},
        };
        VkWriteDescriptorSet writes[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = pipe.desc_set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(ctx.device(), 3, writes, 0, nullptr);

        auto profiler = ctx.create_profiler(4);
        ctx.immediate_submit([&](VkCommandBuffer cmd) {
            profiler.reset(cmd);
            uint32_t s = profiler.begin(cmd, "probe_add_1M");
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &pipe.desc_set, 0, nullptr);
            vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &N);
            vkCmdDispatch(cmd, (N + 255) / 256, 1, 1);
            profiler.end(cmd, s);
        });

        ctx.download_buffer(d_c, h_c.data(), sizeof(float) * N);
        float max_err = 0.0f;
        for (uint32_t i = 0; i < N; ++i) {
            const float ref = h_a[i] * 2.0f + h_b[i];
            max_err = std::max(max_err, std::fabs(h_c[i] - ref));
        }
        const auto scopes = profiler.resolve();
        std::printf("VK_PROBE compute_1M: max_err=%.3e gpu_ms=%.4f PASS=%d\n", max_err,
                    scopes.empty() ? -1.0 : scopes[0].milliseconds, max_err == 0.0f ? 1 : 0);

        ctx.destroy_compute_pipeline(pipe);
        ctx.destroy_buffer(d_a);
        ctx.destroy_buffer(d_b);
        ctx.destroy_buffer(d_c);
        return max_err == 0.0f ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "VK_PROBE FAILED: %s\n", e.what());
        return 4;
    }
}
