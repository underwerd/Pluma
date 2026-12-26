#include "bolt/vulkan/hybrid_dynamic_actor.hpp"

#include "bolt/vulkan/read_gpu.hpp"

#include <cmath>
#include <numbers>

namespace bolt::vk {
    namespace {
        using F3 = std::array<float, 3>;
        using F4 = std::array<float, 4>;
        constexpr auto storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        constexpr auto input = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        constexpr auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        constexpr auto as_stage = VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        // Rounded armour shells. A signed power below one squares up the profile.
        // Independent corners give the same primitive index to rasterization and ray queries.
        enum Finish { Porcelain, Gunmetal, Brass, Visor, Cyan, Ocean, Hem, Rubber };
        std::vector<ActorVertex> automaton() {
            std::vector<ActorVertex> mesh;
            auto shell = [&](int part, Finish finish, F3 center, F3 radius, float exponent = 0.74f, int slices = 12,
                             int stacks = 8) {
                auto corner = [&](int j, int i) {
                    const float a = (j % slices) * 2 * std::numbers::pi_v<float> / slices;
                    const float b = (float(i) / stacks - 0.5f) * std::numbers::pi_v<float>;
                    const float h = (i == 0 || i == stacks) ? 0 : std::cos(b);
                    const F3 d{h * std::cos(a), std::sin(b), h * std::sin(a)};
                    ActorVertex v{};
                    float n2 = 0;
                    for (int k = 0; k < 3; ++k) {
                        const auto power = [&](float e) { return std::copysign(std::pow(std::abs(d[k]), e), d[k]); };
                        v.position_part[k] = center[k] + radius[k] * power(exponent);
                        const float n = power(2 - exponent) / radius[k];
                        v.normal_material[k] = n;
                        n2 += n * n;
                    }
                    for (int k = 0; k < 3; ++k)
                        v.normal_material[k] /= std::sqrt(n2);
                    v.position_part[3] = float(part);
                    v.normal_material[3] = float(finish);
                    return v;
                };
                for (int i = 0; i < stacks; ++i) {
                    for (int j = 0; j < slices; ++j) {
                        auto a = corner(j, i), b = corner(j + 1, i);
                        auto c = corner(j, i + 1), d = corner(j + 1, i + 1);
                        if (i != 0)
                            mesh.insert(mesh.end(), {a, c, b});
                        if (i != stacks - 1)
                            mesh.insert(mesh.end(), {b, c, d});
                    }
                }
            };
            shell(1, Gunmetal, {0, .745f, 0}, {.116f, .09f, .18f});
            shell(1, Brass, {0, .816f, 0}, {.112f, .038f, .136f});
            shell(1, Porcelain, {0, 1.018f, 0}, {.157f, .213f, .211f}, .65f, 20, 12);
            shell(1, Brass, {.148f, 1.04f, 0}, {.024f, .068f, .068f});
            shell(1, Cyan, {.166f, 1.04f, 0}, {.014f, .043f, .043f});
            shell(1, Gunmetal, {0, 1.235f, 0}, {.082f, .082f, .082f});
            shell(2, Porcelain, {0, 1.395f, 0}, {.172f, .151f, .206f}, .62f, 24, 14);
            shell(2, Visor, {.128f, 1.397f, 0}, {.075f, .085f, .189f}, .68f, 20, 10);
            shell(2, Brass, {-.068f, 1.571f, 0}, {.014f, .072f, .014f}, .8f, 8, 6);
            shell(2, Cyan, {-.068f, 1.646f, 0}, {.032f, .032f, .032f}, 1, 10, 6);
            for (int i = 0; i < 2; ++i) {
                const float s = i == 0 ? 1 : -1;
                shell(2, Cyan, {.199f, 1.406f, .067f * s}, {.009f, .039f, .015f}, .65f, 10, 6);
                shell(2, Brass, {0, 1.39f, .205f * s}, {.065f, .065f, .026f});
                shell(2, Gunmetal, {0, 1.39f, .226f * s}, {.042f, .042f, .013f});
                int arm = 3 + i;
                float z = .267f * s;
                shell(arm, Brass, {0, 1.125f, z}, {.099f, .097f, .087f});
                shell(arm, Gunmetal, {0, 1.013f, z}, {.052f, .131f, .05f});
                shell(arm, Rubber, {0, .89f, z}, {.062f, .062f, .062f});
                shell(arm, Porcelain, {0, .775f, z}, {.076f, .112f, .077f}, .6f);
                shell(arm, Brass, {0, .686f, z}, {.077f, .025f, .075f});
                shell(arm, Gunmetal, {0, .612f, z}, {.064f, .076f, .064f});
                int leg = 5 + i * 3;
                z = .108f * s;
                shell(leg, Gunmetal, {0, .542f, z}, {.064f, .188f, .065f});
                shell(leg, Porcelain, {0, .549f, z}, {.081f, .102f, .078f});
                shell(leg + 1, Brass, {0, .375f, z}, {.076f, .076f, .076f});
                shell(leg + 1, Gunmetal, {0, .205f, z}, {.05f, .17f, .051f});
                shell(leg + 1, Porcelain, {0, .231f, z}, {.085f, .108f, .079f}, .65f);
                shell(leg + 2, Porcelain, {.036f, .083f, z}, {.137f, .069f, .086f}, .55f);
                shell(leg + 2, Rubber, {.036f, .027f, z}, {.139f, .027f, .088f}, .42f);
            }
            constexpr int columns = 24, rows = 28;
            for (int j = 0; j < rows; ++j) {
                for (int i = 0; i < columns; ++i) {
                    const bool stripe = i == 0 || i == columns - 1 || j == rows - 1 || j == rows - 4;
                    auto uv = [&](int x, int y) -> ActorVertex {
                        return {{2.f * x / columns - 1, float(y) / rows, 0, 11},
                                {0, 0, 0, float(stripe ? Hem : Ocean)}};
                    };
                    auto a = uv(i, j), b = uv(i + 1, j), c = uv(i, j + 1), d = uv(i + 1, j + 1);
                    mesh.insert(mesh.end(), {a, b, c, b, d, c});
                }
            }
            return mesh;
        }

        void barrier(VkCommandBuffer cmd, VkPipelineStageFlags from, VkAccessFlags written, VkPipelineStageFlags to,
                     VkAccessFlags access) {
            VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            b.srcAccessMask = written;
            b.dstAccessMask = access;
            vkCmdPipelineBarrier(cmd, from, to, 0, 1, &b, 0, nullptr, 0, nullptr);
        }

        void bind_buffer(VkDevice device, const ComputePipeline& pipe, uint32_t slot, const GpuBuffer& buffer) {
            VkDescriptorBufferInfo info{buffer.handle, 0, buffer.size};
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet = pipe.desc_set;
            write.dstBinding = slot;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = &info;
            vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
        }

        template <typename Push>
        void dispatch(VkCommandBuffer cmd, const ComputePipeline& pipe, const Push& push, uint32_t x, uint32_t y = 1,
                      uint32_t z = 1) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &pipe.desc_set, 0, nullptr);
            vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            vkCmdDispatch(cmd, x, y, z);
        }

        // Geometry storage is stable for the entire life of the associated build descriptor.
        struct UpdateableAS {
            AccelerationStructure as{};
            GpuBuffer scratch{};
            VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            VkAccelerationStructureBuildGeometryInfoKHR build{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            VkAccelerationStructureBuildRangeInfoKHR range{};

            void allocate(const VkContext& ctx, VkAccelerationStructureTypeKHR type, uint32_t count) {
                range.primitiveCount = count;
                build.type = type;
                build.flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR |
                              VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
                build.geometryCount = 1;
                build.pGeometries = &geometry;
                VkAccelerationStructureBuildSizesInfoKHR sizes{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
                ctx.pfn_get_as_build_sizes(ctx.device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build,
                                           &count, &sizes);
                as.buffer = ctx.create_buffer(sizes.accelerationStructureSize,
                                              VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, local, true);
                VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
                ci.type = type;
                ci.buffer = as.buffer.handle;
                ci.size = sizes.accelerationStructureSize;
                BOLT_VK_CHECK(ctx.pfn_create_as(ctx.device(), &ci, nullptr, &as.handle));
                VkAccelerationStructureDeviceAddressInfoKHR ai{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
                ai.accelerationStructure = as.handle;
                as.address = ctx.pfn_get_as_device_address(ctx.device(), &ai);
                VkPhysicalDeviceAccelerationStructurePropertiesKHR props{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
                VkPhysicalDeviceProperties2 dev{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                dev.pNext = &props;
                vkGetPhysicalDeviceProperties2(ctx.physical_device(), &dev);
                const VkDeviceSize mask = props.minAccelerationStructureScratchOffsetAlignment - 1;
                scratch = ctx.create_buffer(std::max(sizes.buildScratchSize, sizes.updateScratchSize) + mask, storage,
                                            local, true);
                build.scratchData.deviceAddress = (scratch.address + mask) & ~mask;
                build.dstAccelerationStructure = as.handle;
            }

            void record(const VkContext& ctx, VkCommandBuffer cmd, bool update) const {
                auto b = build;
                b.mode = update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                                : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
                b.srcAccelerationStructure = update ? as.handle : VK_NULL_HANDLE;
                const auto* ranges = &range;
                ctx.pfn_cmd_build_as(cmd, 1, &b, &ranges);
                barrier(cmd, as_stage, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, as_stage | compute,
                        VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
            }

            void destroy(const VkContext& ctx) {
                ctx.destroy_as(as);
                ctx.destroy_buffer(scratch);
            }
        };

        // Match flight_common.glsl, with bit 0 enabling the solved complement.
        struct FlightPush {
            GpuCamera camera{};
            uint32_t g = 1, reps = 1, bounces = 0, flags = 1;
            uint32_t unused[4]{};
        };
        struct FrameData {
            GpuCamera previous;
            VkTransformMatrixKHR model, prior;
            F4 base_scale, probe_gain;
        };
        static_assert(sizeof(FlightPush) == 112 && sizeof(FrameData) == 208);

        struct DeformPush {
            VkTransformMatrixKHR transform;
            float phase;
            uint32_t vertices, instance, reset;
            float breadth;
        };
        struct DrawPush {
            GpuCamera camera;
            VkTransformMatrixKHR transform;
        };
        static_assert(sizeof(DeformPush) == 68 && sizeof(DrawPush) == 128);
    }  // namespace

    VkTransformMatrixKHR ActorPose::transform() const {
        const float c = scale * std::cos(yaw), s = scale * std::sin(yaw);
        return {{{c, 0, -s, x}, {0, scale, 0, y}, {s, 0, c, z}}};
    }

    struct HybridDynamicActorGpu::Impl {
        const VkContext& ctx;
        const GpuScene& scene;
        const GpuVisibilityBuffer& vis;
        TimestampProfiler profiler;
        UpdateableAS blas, tlas;
        GpuBuffer rest{}, curr{}, prev{}, instances{};
        ComputePipeline deform{};
        VkRenderPass pass{};
        VkFramebuffer framebuffer{};
        VkPipelineLayout layout{};
        VkPipeline pipeline{};
        uint32_t vertices = 0, actor_index = 0;
        bool first = true;
        ComputePipeline bake{}, actor{}, room{}, filter{};
        GpuBuffer frame{}, bounds{}, probes{}, colour{}, gi{}, motion{};
        VkBufferView motion_view{};
        GpuCamera last_camera{};
        VkTransformMatrixKHR last_model{};

        void make_lighting(const GpuFlightField& field, const GpuBuffer& rgb, uint32_t area_budget);

        Impl(const VkContext& c, const GpuScene& s, const GpuVisibilityBuffer& v)
            : ctx(c), scene(s), vis(v), profiler(ctx.create_profiler(8)) {}

        ~Impl() {
            for (auto* p : {&bake, &actor, &room, &filter})
                ctx.destroy_compute_pipeline(*p);
            vkDestroyBufferView(ctx.device(), motion_view, nullptr);
            for (auto* b : {&frame, &bounds, &probes, &colour, &gi, &motion})
                ctx.destroy_buffer(*b);
            vkDestroyPipeline(ctx.device(), pipeline, nullptr);
            vkDestroyPipelineLayout(ctx.device(), layout, nullptr);
            vkDestroyFramebuffer(ctx.device(), framebuffer, nullptr);
            vkDestroyRenderPass(ctx.device(), pass, nullptr);
            ctx.destroy_compute_pipeline(deform);
            tlas.destroy(ctx);
            blas.destroy(ctx);
            for (auto* b : {&instances, &rest, &prev, &curr})
                ctx.destroy_buffer(*b);
        }

        void make_raster();
        void draw(VkCommandBuffer cmd, const DrawPush& push) const;

        void animate(VkCommandBuffer cmd, const ActorPose& pose, bool reset) const {
            const DeformPush push{pose.transform(), pose.phase, vertices, actor_index, uint32_t(reset), pose.breadth};
            dispatch(cmd, deform, push, (vertices + 127) / 128);
            barrier(cmd, compute, VK_ACCESS_SHADER_WRITE_BIT, as_stage | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | compute,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT);
        }

        void init() {
            if (!vis.width || !vis.height || scene.scene_blases.size() > instance_id)
                throw std::invalid_argument("Invalid actor target or reserved instance collision");
            const auto mesh = automaton();
            vertices = static_cast<uint32_t>(mesh.size());
            rest = ctx.create_device_buffer(mesh, storage);
            curr = ctx.create_buffer(
                rest.size, input | storage | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                local, true);
            prev = ctx.create_buffer(vertices * sizeof(F4), storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, local);
            blas.geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            blas.geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
            auto& tri = blas.geometry.geometry.triangles;
            tri.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            tri.vertexData.deviceAddress = curr.address;
            tri.vertexStride = sizeof(ActorVertex);
            tri.maxVertex = vertices - 1;
            tri.indexType = VK_INDEX_TYPE_NONE_KHR;
            blas.allocate(ctx, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, vertices / 3);

            std::vector<VkAccelerationStructureInstanceKHR> entries;
            auto add = [&](uint32_t id, uint8_t mask, VkDeviceAddress address) {
                VkAccelerationStructureInstanceKHR inst{};
                inst.transform = ActorPose{}.transform();
                inst.instanceCustomIndex = id;
                inst.mask = mask;
                inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
                inst.accelerationStructureReference = address;
                entries.push_back(inst);
            };
            for (uint32_t c = 0; c < scene.scene_blases.size(); ++c)
                if (scene.scene_blases[c] && scene.host_cell_tri_offset[c] < scene.host_cell_tri_offset[c + 1])
                    add(c, room_mask, scene.scene_blases[c].address);
            actor_index = static_cast<uint32_t>(entries.size());
            add(instance_id, actor_mask, blas.as.address);
            instances = ctx.create_device_buffer(entries, input | storage, true);
            tlas.geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
            auto& data = tlas.geometry.geometry.instances;
            data.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
            data.data.deviceAddress = instances.address;
            tlas.allocate(ctx, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, actor_index + 1);

            std::vector<VkDescriptorSetLayoutBinding> bindings;
            for (uint32_t i = 0; i < 4; ++i)
                bindings.push_back({i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            deform = ctx.create_compute_pipeline(ctx.shader_path("hybrid_actor_deform.comp.spv"), bindings,
                                                 sizeof(DeformPush));
            uint32_t slot = 0;
            for (const auto* buffer : {&rest, &curr, &prev, &instances})
                bind_buffer(ctx.device(), deform, slot++, *buffer);
            make_raster();
            ctx.immediate_submit([&](VkCommandBuffer cmd) {
                animate(cmd, {}, true);
                blas.record(ctx, cmd, false);
                tlas.record(ctx, cmd, false);
            });
        }
    };

    void HybridDynamicActorGpu::Impl::make_raster() {
        VkAttachmentDescription attachments[2]{};
        attachments[0].format = VK_FORMAT_R32G32B32A32_UINT;
        attachments[1].format = VK_FORMAT_D32_SFLOAT;
        for (auto& a : attachments) {
            a.samples = VK_SAMPLE_COUNT_1_BIT;
            a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            a.initialLayout = a.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
        }
        VkAttachmentReference colour{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference depth{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &colour;
        sub.pDepthStencilAttachment = &depth;
        constexpr auto stages = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        constexpr auto writes = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        VkSubpassDependency deps[] = {
            {VK_SUBPASS_EXTERNAL, 0, stages | compute, stages, writes | VK_ACCESS_SHADER_READ_BIT,
             writes | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT, 0},
            {0, VK_SUBPASS_EXTERNAL, stages, compute | VK_PIPELINE_STAGE_TRANSFER_BIT, writes,
             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, 0}};
        VkRenderPassCreateInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rp.attachmentCount = 2;
        rp.pAttachments = attachments;
        rp.subpassCount = 1;
        rp.pSubpasses = &sub;
        rp.dependencyCount = 2;
        rp.pDependencies = deps;
        BOLT_VK_CHECK(vkCreateRenderPass(ctx.device(), &rp, nullptr, &pass));
        VkImageView views[]{vis.vis_image.view, vis.depth_image.view};
        VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fb.renderPass = pass;
        fb.attachmentCount = 2;
        fb.pAttachments = views;
        fb.width = vis.width;
        fb.height = vis.height;
        fb.layers = 1;
        BOLT_VK_CHECK(vkCreateFramebuffer(ctx.device(), &fb, nullptr, &framebuffer));
        VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(DrawPush)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &range;
        BOLT_VK_CHECK(vkCreatePipelineLayout(ctx.device(), &pl, nullptr, &layout));

        VkVertexInputBindingDescription binding{0, sizeof(ActorVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription attr{0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0};
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        vi.vertexBindingDescriptionCount = vi.vertexAttributeDescriptionCount = 1;
        vi.pVertexBindingDescriptions = &binding;
        vi.pVertexAttributeDescriptions = &attr;
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport viewport{0, 0, float(vis.width), float(vis.height), 0, 1};
        VkRect2D rect{{0, 0}, {vis.width, vis.height}};
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = vp.scissorCount = 1;
        vp.pViewports = &viewport;
        vp.pScissors = &rect;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.lineWidth = 1;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState channel{};
        channel.colorWriteMask = 0xf;
        VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        blend.attachmentCount = 1;
        blend.pAttachments = &channel;
        VkPipelineShaderStageCreateInfo shaders[2]{};
        shaders[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        shaders[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        for (auto& sh : shaders) {
            sh.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            sh.pName = "main";
        }
        VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        ci.stageCount = 2;
        ci.pStages = shaders;
        ci.pVertexInputState = &vi;
        ci.pInputAssemblyState = &ia;
        ci.pViewportState = &vp;
        ci.pRasterizationState = &rs;
        ci.pMultisampleState = &ms;
        ci.pDepthStencilState = &ds;
        ci.pColorBlendState = &blend;
        ci.layout = layout;
        ci.renderPass = pass;
        try {
            shaders[0].module = ctx.load_shader_module(ctx.shader_path("hybrid_actor_vis.vert.spv"));
            shaders[1].module = ctx.load_shader_module(ctx.shader_path("hybrid_actor_vis.frag.spv"));
            BOLT_VK_CHECK(vkCreateGraphicsPipelines(ctx.device(), VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline));
        } catch (...) {
            for (auto& sh : shaders)
                vkDestroyShaderModule(ctx.device(), sh.module, nullptr);
            throw;
        }
        for (auto& sh : shaders)
            vkDestroyShaderModule(ctx.device(), sh.module, nullptr);
    }

    void HybridDynamicActorGpu::Impl::draw(VkCommandBuffer cmd, const DrawPush& push) const {
        VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        begin.renderPass = pass;
        begin.framebuffer = framebuffer;
        begin.renderArea.extent = {vis.width, vis.height};
        vkCmdBeginRenderPass(cmd, &begin, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);
        VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &curr.handle, &offset);
        vkCmdDraw(cmd, vertices, 1, 0, 0);
        vkCmdEndRenderPass(cmd);
    }

    HybridDynamicActorGpu::HybridDynamicActorGpu(const VkContext& ctx, const GpuScene& scene,
                                                 const GpuVisibilityBuffer& vis)
        : impl_(std::make_unique<Impl>(ctx, scene, vis)) {
        impl_->init();
    }

    HybridDynamicActorGpu::~HybridDynamicActorGpu() = default;

    const AccelerationStructure& HybridDynamicActorGpu::combined_tlas() const {
        return impl_->tlas.as;
    }
    uint32_t HybridDynamicActorGpu::triangle_count() const {
        return impl_->vertices / 3;
    }
    const GpuBuffer& HybridDynamicActorGpu::curr_verts() const {
        return impl_->curr;
    }
    const GpuBuffer& HybridDynamicActorGpu::prev_verts() const {
        return impl_->prev;
    }

    std::vector<TimestampScope> HybridDynamicActorGpu::render(const GpuCamera& cam, const ActorPose& pose, bool reset,
                                                             float probe_gain) {
        auto& g = *impl_;
        if (!(probe_gain >= 0 && std::isfinite(probe_gain)))
            throw std::invalid_argument("Invalid probe gain");
        if (cam.width != g.vis.width || cam.height != g.vis.height ||
            !(pose.scale > 0 && pose.breadth > 0 && pose.breadth <= 1))
            throw std::invalid_argument("Invalid actor camera dimensions, scale or breadth");
        const auto model = pose.transform();
        const bool cut = reset || g.first;
        if (g.frame) {
            FrameData data{
                cut ? cam : g.last_camera, model, cut ? model : g.last_model,
                {pose.x, pose.y, pose.z, pose.scale}, {probe_gain, 0, 0, 0}};
            g.ctx.upload_buffer(g.frame, &data, sizeof(data));
        }
        g.ctx.immediate_submit([&](VkCommandBuffer cmd) {
            auto& timer = g.profiler;
            timer.reset(cmd);
            const auto total = timer.begin(cmd, "total_dynamic_actor_overhead_ms");
            // Use the same timestamp stage on either side of each interval to avoid overlapping attribution.
            auto measure = [&](const char* label, auto record) {
                const auto id = timer.begin(cmd, label, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
                record();
                timer.end(cmd, id);
            };
            measure("actor_deform_ms", [&] { g.animate(cmd, pose, reset || g.first); });
            measure("blas_refit_ms", [&] { g.blas.record(g.ctx, cmd, true); });
            measure("combined_tlas_ms", [&] { g.tlas.record(g.ctx, cmd, true); });
            measure("actor_raster_ms", [&] { g.draw(cmd, {cam, pose.transform()}); });
            if (g.frame) {
                const FlightPush push{cam};
                const auto x = (cam.width + 7) / 8, y = (cam.height + 7) / 8;
                measure("hybrid_actor_shade_ms", [&] {
                    dispatch(cmd, g.actor, push, x, y);
                    barrier(cmd, compute, VK_ACCESS_SHADER_WRITE_BIT, compute,
                            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
                });
                measure("static_shadow_ao_delta_ms", [&] {
                    dispatch(cmd, g.room, push, x, y);
                    barrier(cmd, compute, VK_ACCESS_SHADER_WRITE_BIT, compute,
                            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
                    dispatch(cmd, g.filter, push, x, y);
                    barrier(cmd, compute, VK_ACCESS_SHADER_WRITE_BIT, compute | VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
                });
            }
            timer.end(cmd, total);
        });
        g.last_camera = cam;
        g.last_model = model;
        g.first = false;
        return g.profiler.resolve();
    }

    void HybridDynamicActorGpu::Impl::make_lighting(const GpuFlightField& field, const GpuBuffer& rgb,
                                                     uint32_t area_budget) {
        const VkDeviceSize pixels = VkDeviceSize(vis.width) * vis.height;
        if (frame || !field.grid_descs || !rgb || rgb.size < pixels * 3 * sizeof(float))
            throw std::invalid_argument("Expected one static field and matching RGB buffer");
        frame = ctx.create_buffer(sizeof(FrameData), storage,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        std::vector<GpuCellBounds> boxes(scene.info.cell_count);
        for (const auto& face : scene.host_region_faces) {
            auto& box = boxes.at(face.cell);
            for (int k = 0; k < 3; ++k) {
                const float lo = face.origin[k] + std::min(0.f, face.eu[k]) + std::min(0.f, face.ev[k]);
                const float hi = face.origin[k] + std::max(0.f, face.eu[k]) + std::max(0.f, face.ev[k]);
                box.aabb_min[k] = box.aabb_min[3] ? std::min(box.aabb_min[k], lo) : lo;
                box.aabb_max[k] = box.aabb_min[3] ? std::max(box.aabb_max[k], hi) : hi;
            }
            box.aabb_min[3] = 1;
        }
        bounds = ctx.create_device_buffer(boxes, storage);
        constexpr uint32_t nx = 24, ny = 16, nz = 24;
        probes = ctx.create_buffer(nx * ny * nz * 6 * sizeof(F4), storage, local);
        constexpr auto output_usage = storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        colour = ctx.create_buffer(pixels * sizeof(F4), output_usage, local);
        gi = ctx.create_buffer(pixels * sizeof(F4), output_usage, local);
        motion = ctx.create_buffer(pixels * sizeof(uint32_t), output_usage | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
                                   local);
        VkBufferViewCreateInfo view{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO};
        view.format = VK_FORMAT_R16G16_SFLOAT;
        view.buffer = motion.handle;
        view.range = pixels * sizeof(uint32_t);
        BOLT_VK_CHECK(vkCreateBufferView(ctx.device(), &view, nullptr, &motion_view));

        const std::pair<uint32_t, const GpuBuffer*> buffers[] = {{2, &scene.info_buf},
                                                                 {3, &scene.tri_meta},
                                                                 {4, &scene.materials},
                                                                 {5, &scene.textures},
                                                                 {6, &scene.texels},
                                                                 {7, &scene.srgb_lut},
                                                                 {9, &scene.area_lights},
                                                                 {10, &scene.point_lamps},
                                                                 {11, &scene.spot_lamps},
                                                                 {12, &scene.directional_lamps},
                                                                 {13, &scene.sky_rgb},
                                                                 {14, &scene.cell_tri_offset},
                                                                 {15, &field.cell_ranges},
                                                                 {16, &field.patches},
                                                                 {17, &field.tri_field_irradiance},
                                                                 {20, &field.grid_descs},
                                                                 {21, &field.grid_voxel_ptr},
                                                                 {22, &field.grid_patch_idx},
                                                                 {31, &curr},
                                                                 {32, &prev},
                                                                 {33, &frame},
                                                                 {34, &bounds},
                                                                 {35, &probes},
                                                                 {36, &rgb},
                                                                 {37, &colour},
                                                                 {38, &motion},
                                                                 {39, &gi}};
        const std::pair<uint32_t, VkAccelerationStructureKHR> trees[] = {
            {0, scene.scene_tlas.handle}, {29, tlas.as.handle}, {30, scene.region_tlas.handle}};
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        auto add = [&](uint32_t slot, VkDescriptorType type) {
            bindings.push_back({slot, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        };
        add(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        for (const auto& b : buffers)
            add(b.first, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        for (const auto& t : trees)
            add(t.first, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);

        auto specialize = [&](ComputePipeline& pipe, uint32_t mode) {
            const uint32_t args[] = {mode, area_budget};
            const VkSpecializationMapEntry entries[] = {{0, 0, sizeof(mode)}, {1, sizeof(mode), sizeof(area_budget)}};
            const VkSpecializationInfo spec{2, entries, sizeof(args), args};
            pipe = ctx.create_compute_pipeline(ctx.shader_path("hybrid_actor_shade.comp.spv"), bindings,
                                               sizeof(FlightPush), &spec);
            for (const auto& [slot, buf] : buffers)
                bind_buffer(ctx.device(), pipe, slot, *buf);
            VkDescriptorImageInfo image{VK_NULL_HANDLE, vis.vis_image.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = pipe.desc_set;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w.dstBinding = 1;
            w.pImageInfo = &image;
            vkUpdateDescriptorSets(ctx.device(), 1, &w, 0, nullptr);
            w.pImageInfo = nullptr;
            w.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
            for (const auto& [slot, handle] : trees) {
                VkWriteDescriptorSetAccelerationStructureKHR as{
                    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
                as.accelerationStructureCount = 1;
                as.pAccelerationStructures = &handle;
                w.dstBinding = slot;
                w.pNext = &as;
                vkUpdateDescriptorSets(ctx.device(), 1, &w, 0, nullptr);
            }
        };
        specialize(bake, 0);
        specialize(actor, 1);
        specialize(room, 2);
        specialize(filter, 3);
        ctx.immediate_submit([&](VkCommandBuffer cmd) {
            dispatch(cmd, bake, FlightPush{}, nx / 8, ny / 8, nz);
            barrier(cmd, compute, VK_ACCESS_SHADER_WRITE_BIT, compute, VK_ACCESS_SHADER_READ_BIT);
        });
        ctx.destroy_compute_pipeline(bake);
    }

    void HybridDynamicActorGpu::bind_flight(const GpuFlightField& field, const GpuBuffer& static_rgb,
                                            uint32_t area_budget) {
        impl_->make_lighting(field, static_rgb, area_budget);
    }

    const GpuBuffer& HybridDynamicActorGpu::output() const {
        return impl_->colour;
    }
    const GpuBuffer& HybridDynamicActorGpu::indirect() const {
        return impl_->gi;
    }
    const GpuBuffer& HybridDynamicActorGpu::motion() const {
        return impl_->motion;
    }
    VkBufferView HybridDynamicActorGpu::motion_view() const {
        return impl_->motion_view;
    }

}  // namespace bolt::vk
