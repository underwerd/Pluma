#include "bolt/vulkan/raster_gpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace bolt::vk {

    namespace {

        VkPipeline create_graphics_pipeline(const VkContext& ctx, VkRenderPass render_pass, VkPipelineLayout layout,
                                            const std::string& vert_spv, const std::string& frag_spv,
                                            uint32_t color_attachments) {
            VkShaderModule vert_mod = ctx.load_shader_module(VkContext::shader_path(vert_spv));
            VkShaderModule frag_mod = VK_NULL_HANDLE;
            try {
                if (!frag_spv.empty()) {
                    frag_mod = ctx.load_shader_module(VkContext::shader_path(frag_spv));
                }

                VkPipelineShaderStageCreateInfo stages[2]{};
                stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
                stages[0].module = vert_mod;
                stages[0].pName = "main";
                uint32_t stage_count = 1;
                if (frag_mod != VK_NULL_HANDLE) {
                    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
                    stages[1].module = frag_mod;
                    stages[1].pName = "main";
                    stage_count = 2;
                }

                VkVertexInputBindingDescription binding{};
                binding.binding = 0;
                binding.stride = 4 * sizeof(float);
                binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

                VkVertexInputAttributeDescription attr{};
                attr.location = 0;
                attr.binding = 0;
                attr.format = VK_FORMAT_R32G32B32A32_SFLOAT;
                attr.offset = 0;

                VkPipelineVertexInputStateCreateInfo vertex_input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
                vertex_input.vertexBindingDescriptionCount = 1;
                vertex_input.pVertexBindingDescriptions = &binding;
                vertex_input.vertexAttributeDescriptionCount = 1;
                vertex_input.pVertexAttributeDescriptions = &attr;

                VkPipelineInputAssemblyStateCreateInfo input_assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
                input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
                input_assembly.primitiveRestartEnable = VK_FALSE;

                VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
                viewport.viewportCount = 1;
                viewport.scissorCount = 1;

                VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
                raster.depthClampEnable = VK_FALSE;
                raster.rasterizerDiscardEnable = VK_FALSE;
                raster.polygonMode = VK_POLYGON_MODE_FILL;
                raster.cullMode = VK_CULL_MODE_NONE;
                raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
                raster.depthBiasEnable = VK_FALSE;
                raster.lineWidth = 1.0f;

                VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
                multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

                VkPipelineDepthStencilStateCreateInfo depth_stencil{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
                depth_stencil.depthTestEnable = VK_TRUE;
                depth_stencil.depthWriteEnable = VK_TRUE;
                depth_stencil.depthCompareOp = VK_COMPARE_OP_LESS;
                depth_stencil.depthBoundsTestEnable = VK_FALSE;
                depth_stencil.stencilTestEnable = VK_FALSE;

                VkPipelineColorBlendAttachmentState blend_att{};
                blend_att.blendEnable = VK_FALSE;
                blend_att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
                                           VK_COLOR_COMPONENT_A_BIT;

                VkPipelineColorBlendStateCreateInfo color_blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
                color_blend.logicOpEnable = VK_FALSE;
                color_blend.attachmentCount = color_attachments;
                color_blend.pAttachments = color_attachments > 0 ? &blend_att : nullptr;

                VkDynamicState dynamic_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
                VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
                dynamic.dynamicStateCount = 2;
                dynamic.pDynamicStates = dynamic_states;

                VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
                pci.pNext = nullptr;  // classic VkRenderPass pipeline: no VK_KHR_dynamic_rendering
                pci.stageCount = stage_count;
                pci.pStages = stages;
                pci.pVertexInputState = &vertex_input;
                pci.pInputAssemblyState = &input_assembly;
                pci.pViewportState = &viewport;
                pci.pRasterizationState = &raster;
                pci.pMultisampleState = &multisample;
                pci.pDepthStencilState = &depth_stencil;
                pci.pColorBlendState = &color_blend;
                pci.pDynamicState = &dynamic;
                pci.layout = layout;
                pci.renderPass = render_pass;
                pci.subpass = 0;
                pci.basePipelineIndex = -1;

                VkPipeline pipeline = VK_NULL_HANDLE;
                BOLT_VK_CHECK(vkCreateGraphicsPipelines(ctx.device(), VK_NULL_HANDLE, 1, &pci, nullptr, &pipeline));
                vkDestroyShaderModule(ctx.device(), vert_mod, nullptr);
                if (frag_mod != VK_NULL_HANDLE) {
                    vkDestroyShaderModule(ctx.device(), frag_mod, nullptr);
                }
                return pipeline;
            } catch (...) {
                vkDestroyShaderModule(ctx.device(), vert_mod, nullptr);
                if (frag_mod != VK_NULL_HANDLE) {
                    vkDestroyShaderModule(ctx.device(), frag_mod, nullptr);
                }
                throw;
            }
        }

        void transition_images(VkCommandBuffer cmd, const VkImageMemoryBarrier* barriers, uint32_t count,
                               VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage) {
            vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, count, barriers);
        }

        struct alignas(16) CellLightPush {
            uint32_t mode = 0;
            uint32_t cell_count = 0;
            uint32_t area_light_count = 0;
            uint32_t spot_count = 0;
            uint32_t width = 0;
            uint32_t height = 0;
            uint32_t flags = 0;
            uint32_t pad0 = 0;
            float plane_eps = 0.0f;
            float depth_bias = 0.0f;
            float scene_radius = 1.0f;
            uint32_t pad1 = 0;
            float cam_eye[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        };
        static_assert(sizeof(CellLightPush) == 64, "CellLightPush must be 64 bytes and fit push limits");

        std::vector<VkDescriptorSetLayoutBinding> cell_light_bindings() {
            std::vector<VkDescriptorSetLayoutBinding> b;
            auto add = [&](uint32_t binding, VkDescriptorType type) {
                VkDescriptorSetLayoutBinding x{};
                x.binding = binding;
                x.descriptorType = type;
                x.descriptorCount = 1;
                x.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                b.push_back(x);
            };
            add(0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);
            add(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);   // tris
            add(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);   // area_lights
            add(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);   // mats
            add(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);   // texs
            add(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);   // texels
            add(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);   // cell_tri_offset
            add(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);   // spot_lamps
            add(8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);  // spot_shadow_all
            add(9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);  // spot_shadow_opaque
            add(10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);  // cell_bounds
            add(11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);  // cell_tri_list
            add(12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);  // cell_tri_ranges
            add(13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);  // spot_descs
            add(14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);   // vis_img
            add(15, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);  // out_data
            return b;
        }

        VkImageView create_array_2d_view(const VkContext& ctx, VkImage image, VkFormat format,
                                         uint32_t layers) {
            VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            iv.image = image;
            iv.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            iv.format = format;
            iv.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
            if (format != VK_FORMAT_D32_SFLOAT) {
                iv.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            }
            VkImageView view = VK_NULL_HANDLE;
            BOLT_VK_CHECK(vkCreateImageView(ctx.device(), &iv, nullptr, &view));
            return view;
        }

        // Creates a sampled/attachment image whose .view is ALWAYS VK_IMAGE_VIEW_TYPE_2D_ARRAY
        // (even when layers == 1, where create_image_2d would make a plain 2D view), and transitions
        // it to VK_IMAGE_LAYOUT_GENERAL so it can be bound to a sampler2DArray descriptor immediately.
        GpuImage create_depth_array_image(const VkContext& ctx, uint32_t width, uint32_t height,
                                          uint32_t layers) {
            GpuImage img = ctx.create_image_2d(
                width, height, VK_FORMAT_D32_SFLOAT,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_IMAGE_ASPECT_DEPTH_BIT, layers);
            try {
                vkDestroyImageView(ctx.device(), img.view, nullptr);
                img.view = VK_NULL_HANDLE;
                img.view = create_array_2d_view(ctx, img.handle, VK_FORMAT_D32_SFLOAT, layers);
                ctx.immediate_submit([&](VkCommandBuffer cmd) {
                    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                    b.srcAccessMask = 0;
                    b.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                      VK_ACCESS_SHADER_READ_BIT;
                    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.image = img.handle;
                    b.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
                    transition_images(cmd, &b, 1, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                });
            } catch (...) {
                ctx.destroy_image(img);
                throw;
            }
            return img;
        }

        AccelerationStructure create_as_from_sizes(const VkContext& ctx, VkDeviceSize size,
                                                   VkAccelerationStructureTypeKHR type) {
            AccelerationStructure as;
            as.buffer = ctx.create_buffer(size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
            VkAccelerationStructureCreateInfoKHR aci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            aci.buffer = as.buffer.handle;
            aci.offset = 0;
            aci.size = size;
            aci.type = type;
            BOLT_VK_CHECK(ctx.pfn_create_as(ctx.device(), &aci, nullptr, &as.handle));
            VkAccelerationStructureDeviceAddressInfoKHR ai{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            ai.accelerationStructure = as.handle;
            as.address = ctx.pfn_get_as_device_address(ctx.device(), &ai);
            return as;
        }

        void as_mem_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                            VkAccessFlags src_access, VkAccessFlags dst_access) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = src_access;
            mb.dstAccessMask = dst_access;
            vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }

        void build_fallback_tlas(const VkContext& ctx, AccelerationStructure& blas_out,
                                 AccelerationStructure& tlas_out, GpuBuffer& verts_out,
                                 GpuBuffer& insts_out) {
            std::vector<float> verts = {0.0f, 0.0f, -1.0f, 1.0f, 1.0f, 0.0f, -1.0f, 1.0f,
                                        0.0f, 1.0f, -1.0f, 1.0f};
            constexpr VkBufferUsageFlags kAsInput =
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            verts_out = ctx.create_device_buffer(verts, kAsInput | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

            VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
            VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            props2.pNext = &as_props;
            vkGetPhysicalDeviceProperties2(ctx.physical_device(), &props2);
            const VkDeviceSize align = std::max<VkDeviceSize>(as_props.minAccelerationStructureScratchOffsetAlignment, 1u);
            auto align_up = [align](VkDeviceSize v) { return ((v + align - 1) / align) * align; };

            VkAccelerationStructureGeometryTrianglesDataKHR td{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
            td.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            td.vertexData.deviceAddress = verts_out.address;
            td.vertexStride = 16;
            td.maxVertex = 2;
            td.indexType = VK_INDEX_TYPE_NONE_KHR;

            VkAccelerationStructureGeometryKHR bgeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            bgeom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            bgeom.geometry.triangles = td;

            VkAccelerationStructureBuildGeometryInfoKHR bbgi{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            bbgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            bbgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            bbgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            bbgi.geometryCount = 1;
            bbgi.pGeometries = &bgeom;

            uint32_t bprim = 1;
            VkAccelerationStructureBuildSizesInfoKHR bsize{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
            ctx.pfn_get_as_build_sizes(ctx.device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bbgi,
                                       &bprim, &bsize);
            blas_out = create_as_from_sizes(ctx, bsize.accelerationStructureSize,
                                            VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);

            VkAccelerationStructureInstanceKHR inst{};
            inst.transform.matrix[0][0] = 1.0f;
            inst.transform.matrix[1][1] = 1.0f;
            inst.transform.matrix[2][2] = 1.0f;
            inst.instanceCustomIndex = 0;
            inst.mask = 0xFFu;
            inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            inst.accelerationStructureReference = blas_out.address;
            std::vector<VkAccelerationStructureInstanceKHR> inst_vec = {inst};
            insts_out = ctx.create_device_buffer(inst_vec, kAsInput | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

            VkAccelerationStructureGeometryInstancesDataKHR id{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
            id.arrayOfPointers = VK_FALSE;
            id.data.deviceAddress = insts_out.address;
            VkAccelerationStructureGeometryKHR tgeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            tgeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
            tgeom.geometry.instances = id;

            VkAccelerationStructureBuildGeometryInfoKHR tbgi{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            tbgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
            tbgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            tbgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            tbgi.geometryCount = 1;
            tbgi.pGeometries = &tgeom;

            uint32_t tprim = 1;
            VkAccelerationStructureBuildSizesInfoKHR tsize{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
            ctx.pfn_get_as_build_sizes(ctx.device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tbgi,
                                       &tprim, &tsize);
            tlas_out = create_as_from_sizes(ctx, tsize.accelerationStructureSize,
                                            VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);

            const VkDeviceSize bscratch_off = 0;
            const VkDeviceSize tscratch_off = align_up(bsize.buildScratchSize);
            GpuBuffer scratch = ctx.create_buffer(align_up(tscratch_off + tsize.buildScratchSize),
                                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
            try {
                ctx.immediate_submit([&](VkCommandBuffer cmd) {
                    as_mem_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                   VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);

                    bbgi.dstAccelerationStructure = blas_out.handle;
                    bbgi.scratchData.deviceAddress = scratch.address + bscratch_off;
                    VkAccelerationStructureBuildRangeInfoKHR brange{};
                    brange.primitiveCount = 1;
                    const VkAccelerationStructureBuildRangeInfoKHR* branges[1] = {&brange};
                    ctx.pfn_cmd_build_as(cmd, 1, &bbgi, branges);

                    as_mem_barrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                   VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                   VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                                   VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                                       VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);

                    tbgi.dstAccelerationStructure = tlas_out.handle;
                    tbgi.scratchData.deviceAddress = scratch.address + tscratch_off;
                    VkAccelerationStructureBuildRangeInfoKHR trange{};
                    trange.primitiveCount = 1;
                    const VkAccelerationStructureBuildRangeInfoKHR* tranges[1] = {&trange};
                    ctx.pfn_cmd_build_as(cmd, 1, &tbgi, tranges);

                    as_mem_barrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                                   VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT);
                });
            } catch (...) {
                ctx.destroy_buffer(scratch);
                throw;
            }
            ctx.destroy_buffer(scratch);
        }

    }  // namespace

    RasterizerGpu::RasterizerGpu(const VkContext& ctx) : ctx_(ctx) {
        VkDevice device = ctx_.device();
        auto cleanup = [&]() {
            ctx_.destroy_compute_pipeline(cell_light_pipe_);
            ctx_.destroy_as(fallback_tlas_);
            ctx_.destroy_as(fallback_blas_);
            ctx_.destroy_buffer(fallback_as_verts_);
            ctx_.destroy_buffer(fallback_as_insts_);
            ctx_.destroy_buffer(dummy_ssbo_);
            ctx_.destroy_image(dummy_vis_image_);
            ctx_.destroy_image(dummy_depth_array_);
            if (dummy_sampler_ != VK_NULL_HANDLE) {
                vkDestroySampler(device, dummy_sampler_, nullptr);
                dummy_sampler_ = VK_NULL_HANDLE;
            }
            if (vis_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(device, vis_pipeline_, nullptr);
            if (lamp_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(device, lamp_pipeline_, nullptr);
            if (vis_pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, vis_pipe_layout_, nullptr);
            if (lamp_pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, lamp_pipe_layout_, nullptr);
            if (vis_compat_rp_ != VK_NULL_HANDLE) vkDestroyRenderPass(device, vis_compat_rp_, nullptr);
            if (lamp_compat_rp_ != VK_NULL_HANDLE) vkDestroyRenderPass(device, lamp_compat_rp_, nullptr);
            if (vis_set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, vis_set_layout_, nullptr);
            if (desc_pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, desc_pool_, nullptr);
            vis_pipeline_ = lamp_pipeline_ = VK_NULL_HANDLE;
            vis_pipe_layout_ = lamp_pipe_layout_ = VK_NULL_HANDLE;
            vis_compat_rp_ = lamp_compat_rp_ = VK_NULL_HANDLE;
            vis_set_layout_ = VK_NULL_HANDLE;
            desc_pool_ = VK_NULL_HANDLE;
        };

        try {
            // Classic visibility render pass: RGBA32UI color + D32_SFLOAT depth, both ending in GENERAL.
            VkAttachmentDescription vis_atts[2]{};
            vis_atts[0].format = VK_FORMAT_R32G32B32A32_UINT;
            vis_atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
            vis_atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            vis_atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            vis_atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            vis_atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            vis_atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            vis_atts[0].finalLayout = VK_IMAGE_LAYOUT_GENERAL;

            vis_atts[1].format = VK_FORMAT_D32_SFLOAT;
            vis_atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
            vis_atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            vis_atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            vis_atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            vis_atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            vis_atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            vis_atts[1].finalLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkAttachmentReference vis_color_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkAttachmentReference vis_depth_ref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

            VkSubpassDescription vis_subpass{};
            vis_subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            vis_subpass.colorAttachmentCount = 1;
            vis_subpass.pColorAttachments = &vis_color_ref;
            vis_subpass.pDepthStencilAttachment = &vis_depth_ref;

            VkSubpassDependency vis_deps[2]{};
            vis_deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
            vis_deps[0].dstSubpass = 0;
            vis_deps[0].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
            vis_deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
            vis_deps[0].srcAccessMask = 0;
            vis_deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

            vis_deps[1].srcSubpass = 0;
            vis_deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
            vis_deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            vis_deps[1].dstStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
            vis_deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            vis_deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;

            VkRenderPassCreateInfo vis_rp_ci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
            vis_rp_ci.attachmentCount = 2;
            vis_rp_ci.pAttachments = vis_atts;
            vis_rp_ci.subpassCount = 1;
            vis_rp_ci.pSubpasses = &vis_subpass;
            vis_rp_ci.dependencyCount = 2;
            vis_rp_ci.pDependencies = vis_deps;
            BOLT_VK_CHECK(vkCreateRenderPass(device, &vis_rp_ci, nullptr, &vis_compat_rp_));

            // Classic depth-only lamp shadow map render pass.
            VkAttachmentDescription lamp_att{};
            lamp_att.format = VK_FORMAT_D32_SFLOAT;
            lamp_att.samples = VK_SAMPLE_COUNT_1_BIT;
            lamp_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            lamp_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            lamp_att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            lamp_att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            lamp_att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            lamp_att.finalLayout = VK_IMAGE_LAYOUT_GENERAL;

            VkAttachmentReference lamp_depth_ref{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription lamp_subpass{};
            lamp_subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            lamp_subpass.colorAttachmentCount = 0;
            lamp_subpass.pDepthStencilAttachment = &lamp_depth_ref;

            VkSubpassDependency lamp_deps[2]{};
            lamp_deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
            lamp_deps[0].dstSubpass = 0;
            lamp_deps[0].srcStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
            lamp_deps[0].dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            lamp_deps[0].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
            lamp_deps[0].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

            lamp_deps[1].srcSubpass = 0;
            lamp_deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
            lamp_deps[1].srcStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            lamp_deps[1].dstStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                        VK_PIPELINE_STAGE_TRANSFER_BIT |
                                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            lamp_deps[1].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            lamp_deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;

            VkRenderPassCreateInfo lamp_rp_ci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
            lamp_rp_ci.attachmentCount = 1;
            lamp_rp_ci.pAttachments = &lamp_att;
            lamp_rp_ci.subpassCount = 1;
            lamp_rp_ci.pSubpasses = &lamp_subpass;
            lamp_rp_ci.dependencyCount = 2;
            lamp_rp_ci.pDependencies = lamp_deps;
            BOLT_VK_CHECK(vkCreateRenderPass(device, &lamp_rp_ci, nullptr, &lamp_compat_rp_));

            // Descriptors: set 0 binding 0 = scene.tri_meta (storage buffer, vertex stage).
            VkDescriptorSetLayoutBinding meta_binding{};
            meta_binding.binding = 0;
            meta_binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            meta_binding.descriptorCount = 1;
            meta_binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

            VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            dsl_ci.bindingCount = 1;
            dsl_ci.pBindings = &meta_binding;
            BOLT_VK_CHECK(vkCreateDescriptorSetLayout(device, &dsl_ci, nullptr, &vis_set_layout_));

            const uint32_t pc_size = static_cast<uint32_t>(sizeof(GpuCamera));
            VkPushConstantRange vis_pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, pc_size};
            VkPipelineLayoutCreateInfo vis_pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            vis_pl_ci.setLayoutCount = 1;
            vis_pl_ci.pSetLayouts = &vis_set_layout_;
            vis_pl_ci.pushConstantRangeCount = 1;
            vis_pl_ci.pPushConstantRanges = &vis_pcr;
            BOLT_VK_CHECK(vkCreatePipelineLayout(device, &vis_pl_ci, nullptr, &vis_pipe_layout_));

            VkPushConstantRange lamp_pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, pc_size};
            VkPipelineLayoutCreateInfo lamp_pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            lamp_pl_ci.pushConstantRangeCount = 1;
            lamp_pl_ci.pPushConstantRanges = &lamp_pcr;
            BOLT_VK_CHECK(vkCreatePipelineLayout(device, &lamp_pl_ci, nullptr, &lamp_pipe_layout_));

            VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64};
            VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            pool_ci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
            pool_ci.maxSets = 64;
            pool_ci.poolSizeCount = 1;
            pool_ci.pPoolSizes = &pool_size;
            BOLT_VK_CHECK(vkCreateDescriptorPool(device, &pool_ci, nullptr, &desc_pool_));

            vis_pipeline_ = create_graphics_pipeline(ctx_, vis_compat_rp_, vis_pipe_layout_,
                                                     "camera_vis.vert.spv", "camera_vis.frag.spv", 1);
            lamp_pipeline_ = create_graphics_pipeline(ctx_, lamp_compat_rp_, lamp_pipe_layout_,
                                                      "lamp_map.vert.spv", "lamp_map.frag.spv", 0);

            // Persistent fallback resources for cell_light_mask compute bindings (never dereferenced
            // in Mode 0, kept tiny and valid so every descriptor in the set is always well-formed).
            dummy_ssbo_ = ctx_.create_buffer(256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            dummy_vis_image_ = ctx_.create_image_2d(1, 1, VK_FORMAT_R32G32B32A32_UINT,
                                                    VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
            dummy_depth_array_ = create_depth_array_image(ctx_, 1, 1, 1);
            ctx_.immediate_submit([&](VkCommandBuffer cmd) {
                VkImageMemoryBarrier vb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                vb.srcAccessMask = 0;
                vb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                vb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                vb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                vb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                vb.image = dummy_vis_image_.handle;
                vb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                transition_images(cmd, &vb, 1, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                  VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            });

            VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
            sci.magFilter = VK_FILTER_NEAREST;
            sci.minFilter = VK_FILTER_NEAREST;
            sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.minLod = 0.0f;
            sci.maxLod = 0.0f;
            sci.compareEnable = VK_FALSE;
            sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
            BOLT_VK_CHECK(vkCreateSampler(device, &sci, nullptr, &dummy_sampler_));

            const bool has_rq = ctx_.features().ray_query && ctx_.features().acceleration_structure &&
                                ctx_.pfn_create_as != nullptr && ctx_.pfn_cmd_build_as != nullptr &&
                                ctx_.pfn_get_as_build_sizes != nullptr &&
                                ctx_.pfn_get_as_device_address != nullptr &&
                                ctx_.pfn_destroy_as != nullptr;
            if (has_rq) {
                build_fallback_tlas(ctx_, fallback_blas_, fallback_tlas_, fallback_as_verts_,
                                    fallback_as_insts_);
                cell_light_pipe_ = ctx_.create_compute_pipeline(
                    VkContext::shader_path("cell_light_mask.comp.spv"),
                                                                cell_light_bindings(),
                                                                static_cast<uint32_t>(sizeof(CellLightPush)));
            }
        } catch (...) {
            cleanup();
            throw;
        }
    }

    RasterizerGpu::~RasterizerGpu() {
        VkDevice device = ctx_.device();
        ctx_.destroy_compute_pipeline(cell_light_pipe_);
        ctx_.destroy_as(fallback_tlas_);
        ctx_.destroy_as(fallback_blas_);
        ctx_.destroy_buffer(fallback_as_verts_);
        ctx_.destroy_buffer(fallback_as_insts_);
        ctx_.destroy_buffer(dummy_ssbo_);
        ctx_.destroy_image(dummy_vis_image_);
        ctx_.destroy_image(dummy_depth_array_);
        if (dummy_sampler_ != VK_NULL_HANDLE) vkDestroySampler(device, dummy_sampler_, nullptr);
        if (vis_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(device, vis_pipeline_, nullptr);
        if (lamp_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(device, lamp_pipeline_, nullptr);
        if (vis_pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, vis_pipe_layout_, nullptr);
        if (lamp_pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, lamp_pipe_layout_, nullptr);
        if (vis_compat_rp_ != VK_NULL_HANDLE) vkDestroyRenderPass(device, vis_compat_rp_, nullptr);
        if (lamp_compat_rp_ != VK_NULL_HANDLE) vkDestroyRenderPass(device, lamp_compat_rp_, nullptr);
        if (vis_set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, vis_set_layout_, nullptr);
        if (desc_pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, desc_pool_, nullptr);
    }

    GpuVisibilityBuffer RasterizerGpu::create_visibility_buffer(uint32_t width, uint32_t height) const {
        if (width == 0 || height == 0) {
            throw std::invalid_argument("RasterizerGpu::create_visibility_buffer: zero width or height");
        }
        GpuVisibilityBuffer vb;
        vb.width = width;
        vb.height = height;
        try {
            vb.vis_image = ctx_.create_image_2d(
                width, height, VK_FORMAT_R32G32B32A32_UINT,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                    VK_IMAGE_USAGE_STORAGE_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT);
            vb.depth_image = ctx_.create_image_2d(
                width, height, VK_FORMAT_D32_SFLOAT,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_IMAGE_ASPECT_DEPTH_BIT);

            VkImageView views[2] = {vb.vis_image.view, vb.depth_image.view};
            VkFramebufferCreateInfo fb_ci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            fb_ci.renderPass = vis_compat_rp_;
            fb_ci.attachmentCount = 2;
            fb_ci.pAttachments = views;
            fb_ci.width = width;
            fb_ci.height = height;
            fb_ci.layers = 1;
            BOLT_VK_CHECK(vkCreateFramebuffer(ctx_.device(), &fb_ci, nullptr, &vb.framebuffer));
            vb.render_pass = vis_compat_rp_;

            // Set both images into VK_IMAGE_LAYOUT_GENERAL from the start (render pass leaves them there too).
            VkImageMemoryBarrier barriers[2]{};
            for (int i = 0; i < 2; ++i) {
                barriers[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                barriers[i].srcAccessMask = 0;
                barriers[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
                barriers[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                barriers[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            }
            barriers[0].image = vb.vis_image.handle;
            barriers[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            barriers[1].image = vb.depth_image.handle;
            barriers[1].subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            ctx_.immediate_submit([&](VkCommandBuffer cmd) {
                transition_images(cmd, barriers, 2, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            });
        } catch (...) {
            destroy_visibility_buffer(vb);
            throw;
        }
        return vb;
    }

    void RasterizerGpu::destroy_visibility_buffer(GpuVisibilityBuffer& vb) const {
        if (vb.framebuffer != VK_NULL_HANDLE) {
            vkDestroyFramebuffer(ctx_.device(), vb.framebuffer, nullptr);
            vb.framebuffer = VK_NULL_HANDLE;
        }
        ctx_.destroy_image(vb.vis_image);
        ctx_.destroy_image(vb.depth_image);
        vb.render_pass = VK_NULL_HANDLE;
        vb.width = vb.height = 0;
    }

    double RasterizerGpu::render_camera_visibility(const GpuScene& scene, const GpuCamera& camera,
                                                   const GpuVisibilityBuffer& target) const {
        if (target.framebuffer == VK_NULL_HANDLE || target.width == 0 || target.height == 0) {
            throw std::invalid_argument("RasterizerGpu::render_camera_visibility: invalid target");
        }
        if (scene.tri_vertices.handle == VK_NULL_HANDLE || scene.tri_meta.handle == VK_NULL_HANDLE) {
            throw std::invalid_argument("RasterizerGpu::render_camera_visibility: scene buffers missing");
        }

        VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ds_ai.descriptorPool = desc_pool_;
        ds_ai.descriptorSetCount = 1;
        ds_ai.pSetLayouts = &vis_set_layout_;
        VkDescriptorSet desc_set = VK_NULL_HANDLE;
        BOLT_VK_CHECK(vkAllocateDescriptorSets(ctx_.device(), &ds_ai, &desc_set));

        try {
            VkDescriptorBufferInfo meta_info{scene.tri_meta.handle, 0, scene.tri_meta.size};
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet = desc_set;
            write.dstBinding = 0;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = &meta_info;
            vkUpdateDescriptorSets(ctx_.device(), 1, &write, 0, nullptr);

            auto profiler = ctx_.create_profiler(2);
            ctx_.immediate_submit([&](VkCommandBuffer cmd) {
                profiler.reset(cmd);
                const uint32_t scope = profiler.begin(cmd, "camera_vis");

                VkClearValue clears[2]{};
                clears[0].color.uint32[0] = 0xFFFFFFFFu;
                clears[0].color.uint32[1] = 0xFFFFFFFFu;
                clears[0].color.uint32[2] = 0u;
                clears[0].color.uint32[3] = 0u;
                clears[1].depthStencil.depth = 1.0f;
                clears[1].depthStencil.stencil = 0u;

                VkRenderPassBeginInfo rp_bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                rp_bi.renderPass = vis_compat_rp_;
                rp_bi.framebuffer = target.framebuffer;
                rp_bi.renderArea.offset = {0, 0};
                rp_bi.renderArea.extent = {target.width, target.height};
                rp_bi.clearValueCount = 2;
                rp_bi.pClearValues = clears;
                vkCmdBeginRenderPass(cmd, &rp_bi, VK_SUBPASS_CONTENTS_INLINE);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vis_pipeline_);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vis_pipe_layout_, 0, 1, &desc_set, 0, nullptr);
                vkCmdPushConstants(cmd, vis_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0,
                                   static_cast<uint32_t>(sizeof(GpuCamera)), &camera);

                VkViewport viewport{0.0f, 0.0f, static_cast<float>(target.width), static_cast<float>(target.height), 0.0f, 1.0f};
                VkRect2D scissor{{0, 0}, {target.width, target.height}};
                vkCmdSetViewport(cmd, 0, 1, &viewport);
                vkCmdSetScissor(cmd, 0, 1, &scissor);

                VkBuffer vbuf = scene.tri_vertices.handle;
                VkDeviceSize offset = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &vbuf, &offset);
                vkCmdDraw(cmd, scene.info.triangle_count * 3u, 1u, 0u, 0u);

                vkCmdEndRenderPass(cmd);
                // finalLayout of render pass already put both images in VK_IMAGE_LAYOUT_GENERAL for compute read.
                profiler.end(cmd, scope);
            });

            vkFreeDescriptorSets(ctx_.device(), desc_pool_, 1, &desc_set);
            const auto scopes = profiler.resolve();
            return scopes.empty() ? 0.0 : scopes[0].milliseconds;
        } catch (...) {
            vkFreeDescriptorSets(ctx_.device(), desc_pool_, 1, &desc_set);
            throw;
        }
    }

    GpuLampMaps RasterizerGpu::create_lamp_maps(uint32_t count, uint32_t resolution) const {
        if (count == 0 || resolution == 0) {
            throw std::invalid_argument("RasterizerGpu::create_lamp_maps: zero count or resolution");
        }
        GpuLampMaps maps;
        maps.count = count;
        maps.resolution = resolution;
        maps.render_pass = lamp_compat_rp_;
        maps.depth_images.reserve(count);
        maps.framebuffers.reserve(count);
        try {
            for (uint32_t i = 0; i < count; ++i) {
                GpuImage img = ctx_.create_image_2d(
                    resolution, resolution, VK_FORMAT_D32_SFLOAT,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    VK_IMAGE_ASPECT_DEPTH_BIT);
                maps.depth_images.push_back(img);

                VkImageView view = img.view;
                VkFramebufferCreateInfo fb_ci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
                fb_ci.renderPass = lamp_compat_rp_;
                fb_ci.attachmentCount = 1;
                fb_ci.pAttachments = &view;
                fb_ci.width = resolution;
                fb_ci.height = resolution;
                fb_ci.layers = 1;
                VkFramebuffer fb = VK_NULL_HANDLE;
                BOLT_VK_CHECK(vkCreateFramebuffer(ctx_.device(), &fb_ci, nullptr, &fb));
                maps.framebuffers.push_back(fb);
            }
        } catch (...) {
            destroy_lamp_maps(maps);
            throw;
        }
        return maps;
    }

    void RasterizerGpu::destroy_lamp_maps(GpuLampMaps& maps) const {
        for (VkFramebuffer fb : maps.framebuffers) {
            if (fb != VK_NULL_HANDLE) {
                vkDestroyFramebuffer(ctx_.device(), fb, nullptr);
            }
        }
        maps.framebuffers.clear();
        for (GpuImage& img : maps.depth_images) {
            ctx_.destroy_image(img);
        }
        maps.depth_images.clear();
        maps.count = 0;
        maps.resolution = 0;
        maps.render_pass = VK_NULL_HANDLE;
    }

    double RasterizerGpu::render_lamp_maps(const GpuScene& scene, const std::vector<LampViewSpec>& views,
                                           const GpuLampMaps& target) const {
        const uint32_t n = static_cast<uint32_t>(
            std::min({views.size(), target.framebuffers.size(), target.depth_images.size()}));
        if (n == 0) {
            return 0.0;
        }
        if (scene.tri_vertices.handle == VK_NULL_HANDLE || scene.info.triangle_count == 0) {
            throw std::invalid_argument("RasterizerGpu::render_lamp_maps: scene vertices missing or empty");
        }

        auto profiler = ctx_.create_profiler(2);
        ctx_.immediate_submit([&](VkCommandBuffer cmd) {
            profiler.reset(cmd);
            const uint32_t scope = profiler.begin(cmd, "lamp_maps");

            for (uint32_t i = 0; i < n; ++i) {
                uint32_t w = target.depth_images[i].width;
                uint32_t h = target.depth_images[i].height;
                if (w == 0 || h == 0) {
                    w = target.resolution != 0 ? target.resolution : views[i].resolution;
                    h = w;
                }

                VkClearValue clear{};
                clear.depthStencil.depth = 1.0f;
                clear.depthStencil.stencil = 0u;

                VkRenderPassBeginInfo rp_bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                rp_bi.renderPass = lamp_compat_rp_;
                rp_bi.framebuffer = target.framebuffers[i];
                rp_bi.renderArea.offset = {0, 0};
                rp_bi.renderArea.extent = {w, h};
                rp_bi.clearValueCount = 1;
                rp_bi.pClearValues = &clear;
                vkCmdBeginRenderPass(cmd, &rp_bi, VK_SUBPASS_CONTENTS_INLINE);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lamp_pipeline_);
                vkCmdPushConstants(cmd, lamp_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0,
                                   static_cast<uint32_t>(sizeof(GpuCamera)), &views[i].view);

                VkViewport viewport{0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
                VkRect2D scissor{{0, 0}, {w, h}};
                vkCmdSetViewport(cmd, 0, 1, &viewport);
                vkCmdSetScissor(cmd, 0, 1, &scissor);

                VkBuffer vbuf = scene.tri_vertices.handle;
                VkDeviceSize offset = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &vbuf, &offset);
                vkCmdDraw(cmd, scene.info.triangle_count * 3u, 1u, 0u, 0u);

                vkCmdEndRenderPass(cmd);
            }

            profiler.end(cmd, scope);
        });

        const auto scopes = profiler.resolve();
        return scopes.empty() ? 0.0 : scopes[0].milliseconds;
    }

    void RasterizerGpu::download_visibility(const GpuVisibilityBuffer& vb, std::vector<uint32_t>& out_rgba32ui,
                                            std::vector<float>& out_depth) const {
        if (vb.vis_image.handle == VK_NULL_HANDLE || vb.depth_image.handle == VK_NULL_HANDLE ||
            vb.width == 0 || vb.height == 0) {
            throw std::invalid_argument("RasterizerGpu::download_visibility: invalid visibility buffer");
        }
        const uint32_t width = vb.width;
        const uint32_t height = vb.height;
        const VkDeviceSize vis_bytes = static_cast<VkDeviceSize>(width) * height * 4 * sizeof(uint32_t);
        const VkDeviceSize depth_bytes = static_cast<VkDeviceSize>(width) * height * sizeof(float);

        out_rgba32ui.resize(static_cast<size_t>(width) * height * 4);
        out_depth.resize(static_cast<size_t>(width) * height);

        GpuBuffer staging_vis = ctx_.create_buffer(
            vis_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        GpuBuffer staging_depth = ctx_.create_buffer(
            depth_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

        try {
            ctx_.immediate_submit([&](VkCommandBuffer cmd) {
                VkImageMemoryBarrier to_transfer[2]{};
                for (int i = 0; i < 2; ++i) {
                    to_transfer[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_transfer[i].srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
                    to_transfer[i].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    to_transfer[i].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                    to_transfer[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    to_transfer[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    to_transfer[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                }
                to_transfer[0].image = vb.vis_image.handle;
                to_transfer[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                to_transfer[1].image = vb.depth_image.handle;
                to_transfer[1].subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
                transition_images(cmd, to_transfer, 2, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

                VkBufferImageCopy regions[2]{};
                regions[0].bufferOffset = 0;
                regions[0].bufferRowLength = 0;
                regions[0].bufferImageHeight = 0;
                regions[0].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                regions[0].imageOffset = {0, 0, 0};
                regions[0].imageExtent = {width, height, 1};
                regions[1] = regions[0];
                regions[1].imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;

                vkCmdCopyImageToBuffer(cmd, vb.vis_image.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       staging_vis.handle, 1, &regions[0]);
                vkCmdCopyImageToBuffer(cmd, vb.depth_image.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       staging_depth.handle, 1, &regions[1]);

                VkImageMemoryBarrier back_to_general[2] = {to_transfer[0], to_transfer[1]};
                for (int i = 0; i < 2; ++i) {
                    back_to_general[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    back_to_general[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                    back_to_general[i].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    back_to_general[i].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                }
                transition_images(cmd, back_to_general, 2, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            });

            ctx_.download_buffer(staging_vis, out_rgba32ui.data(), vis_bytes);
            ctx_.download_buffer(staging_depth, out_depth.data(), depth_bytes);
        } catch (...) {
            ctx_.destroy_buffer(staging_vis);
            ctx_.destroy_buffer(staging_depth);
            throw;
        }
        ctx_.destroy_buffer(staging_vis);
        ctx_.destroy_buffer(staging_depth);
    }

    GpuSpotShadowMaps RasterizerGpu::create_spot_shadow_maps(uint32_t spot_count, uint32_t resolution) const {
        if (spot_count == 0 || resolution == 0) {
            throw std::invalid_argument("RasterizerGpu::create_spot_shadow_maps: zero spot_count or resolution");
        }
        GpuSpotShadowMaps maps;
        maps.spot_count = spot_count;
        maps.resolution = resolution;
        maps.render_pass = lamp_compat_rp_;
        maps.host_descs.resize(spot_count, GpuSpotShadowDesc{});

        VkDevice device = ctx_.device();
        try {
            maps.depth_all = create_depth_array_image(ctx_, resolution, resolution, spot_count);
            maps.depth_opaque = create_depth_array_image(ctx_, resolution, resolution, spot_count);

            VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
            sci.magFilter = VK_FILTER_NEAREST;
            sci.minFilter = VK_FILTER_NEAREST;
            sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.minLod = 0.0f;
            sci.maxLod = 0.0f;
            sci.compareEnable = VK_FALSE;
            sci.anisotropyEnable = VK_FALSE;
            sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
            BOLT_VK_CHECK(vkCreateSampler(device, &sci, nullptr, &maps.sampler));

            maps.fb_views_all.reserve(spot_count);
            maps.fb_views_opaque.reserve(spot_count);
            maps.framebuffers_all.reserve(spot_count);
            maps.framebuffers_opaque.reserve(spot_count);

            for (uint32_t i = 0; i < spot_count; ++i) {
                auto make_fb_view = [&](VkImage image) {
                    VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                    iv.image = image;
                    iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
                    iv.format = VK_FORMAT_D32_SFLOAT;
                    iv.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, i, 1};
                    VkImageView v = VK_NULL_HANDLE;
                    BOLT_VK_CHECK(vkCreateImageView(device, &iv, nullptr, &v));
                    return v;
                };
                VkImageView va = make_fb_view(maps.depth_all.handle);
                maps.fb_views_all.push_back(va);
                VkImageView vo = make_fb_view(maps.depth_opaque.handle);
                maps.fb_views_opaque.push_back(vo);

                VkFramebufferCreateInfo fb_ci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
                fb_ci.renderPass = lamp_compat_rp_;
                fb_ci.attachmentCount = 1;
                fb_ci.width = resolution;
                fb_ci.height = resolution;
                fb_ci.layers = 1;
                fb_ci.pAttachments = &va;
                VkFramebuffer fba = VK_NULL_HANDLE;
                BOLT_VK_CHECK(vkCreateFramebuffer(device, &fb_ci, nullptr, &fba));
                maps.framebuffers_all.push_back(fba);
                fb_ci.pAttachments = &vo;
                VkFramebuffer fbo = VK_NULL_HANDLE;
                BOLT_VK_CHECK(vkCreateFramebuffer(device, &fb_ci, nullptr, &fbo));
                maps.framebuffers_opaque.push_back(fbo);
            }

            maps.desc_buffer = ctx_.create_buffer(
                static_cast<VkDeviceSize>(sizeof(GpuSpotShadowDesc)) * spot_count,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        } catch (...) {
            destroy_spot_shadow_maps(maps);
            throw;
        }
        return maps;
    }

    void RasterizerGpu::destroy_spot_shadow_maps(GpuSpotShadowMaps& maps) const {
        VkDevice device = ctx_.device();
        for (VkFramebuffer fb : maps.framebuffers_all) {
            if (fb != VK_NULL_HANDLE) vkDestroyFramebuffer(device, fb, nullptr);
        }
        for (VkFramebuffer fb : maps.framebuffers_opaque) {
            if (fb != VK_NULL_HANDLE) vkDestroyFramebuffer(device, fb, nullptr);
        }
        for (VkImageView v : maps.fb_views_all) {
            if (v != VK_NULL_HANDLE) vkDestroyImageView(device, v, nullptr);
        }
        for (VkImageView v : maps.fb_views_opaque) {
            if (v != VK_NULL_HANDLE) vkDestroyImageView(device, v, nullptr);
        }
        maps.framebuffers_all.clear();
        maps.framebuffers_opaque.clear();
        maps.fb_views_all.clear();
        maps.fb_views_opaque.clear();

        ctx_.destroy_buffer(maps.opaque_indices);
        ctx_.destroy_buffer(maps.desc_buffer);
        ctx_.destroy_image(maps.depth_all);
        ctx_.destroy_image(maps.depth_opaque);
        if (maps.sampler != VK_NULL_HANDLE) {
            vkDestroySampler(device, maps.sampler, nullptr);
            maps.sampler = VK_NULL_HANDLE;
        }
        maps.host_descs.clear();
        maps.spot_count = 0;
        maps.resolution = 0;
        maps.opaque_index_count = 0;
        maps.has_non_opaque = false;
        maps.render_pass = VK_NULL_HANDLE;
    }

    double RasterizerGpu::render_spot_shadow_maps(const Scene& scene, const GpuScene& gpu_scene,
                                                  GpuSpotShadowMaps& target,
                                                  const std::vector<uint32_t>* opaque_tri_indices) const {
        if (target.spot_count == 0 || target.resolution == 0 ||
            target.framebuffers_all.size() < target.spot_count ||
            target.framebuffers_opaque.size() < target.spot_count || target.desc_buffer.mapped == nullptr) {
            throw std::invalid_argument("RasterizerGpu::render_spot_shadow_maps: invalid target");
        }
        if (gpu_scene.tri_vertices.handle == VK_NULL_HANDLE || gpu_scene.info.triangle_count == 0) {
            throw std::invalid_argument("RasterizerGpu::render_spot_shadow_maps: scene triangles missing");
        }

        float radius = gpu_scene.info.scene_radius;
        if (!(radius > 0.0f) && !scene.triangles.empty()) {
            Vec3 lo = scene.triangles[0].p[0], hi = scene.triangles[0].p[0];
            for (const Triangle& t : scene.triangles) {
                for (int k = 0; k < 3; ++k) {
                    lo.x = std::min(lo.x, t.p[k].x);
                    lo.y = std::min(lo.y, t.p[k].y);
                    lo.z = std::min(lo.z, t.p[k].z);
                    hi.x = std::max(hi.x, t.p[k].x);
                    hi.y = std::max(hi.y, t.p[k].y);
                    hi.z = std::max(hi.z, t.p[k].z);
                }
            }
            radius = static_cast<float>(0.5 * bolt::length(hi - lo));
        }
        if (!(radius > 0.0f)) {
            radius = 1.0f;
        }

        const uint32_t n_spots =
            std::min<uint32_t>(target.spot_count, static_cast<uint32_t>(scene.spots.size()));
        std::vector<GpuCamera> views(std::max<uint32_t>(n_spots, 1u), GpuCamera{});
        std::vector<GpuSpotShadowDesc> descs(target.spot_count, GpuSpotShadowDesc{});

        const float z_near = std::max(1.0e-3f, 1.0e-3f * radius);
        const float z_far = std::max(3.0f * radius, 10.0f * z_near);

        for (uint32_t i = 0; i < n_spots; ++i) {
            const SpotLamp& sp = scene.spots[i];
            Vec3 eye = sp.position;
            Vec3 fwd = sp.axis;
            const Real fl = bolt::length(fwd);
            fwd = fl > 1e-12 ? (Real(1.0) / fl) * fwd : Vec3{0.0f, -1.0f, 0.0f};
            Vec3 ref_up = std::abs(fwd.y) > 0.9 ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
            Vec3 right = bolt::normalize(bolt::cross(fwd, ref_up));
            Vec3 up = bolt::normalize(bolt::cross(right, fwd));

            double fov = 2.0 * static_cast<double>(sp.outer_angle) * 1.02;
            // 170 deg = 2.9670597 rad; clamp strictly below 170 deg.
            fov = std::min(std::max(fov, static_cast<double>(1.0e-4)), static_cast<double>(2.96));
            const float tan_half = static_cast<float>(std::tan(0.5 * fov));

            GpuCamera& vc = views[i];
            vc = GpuCamera{};
            vc.eye[0] = static_cast<float>(eye.x);
            vc.eye[1] = static_cast<float>(eye.y);
            vc.eye[2] = static_cast<float>(eye.z);
            vc.tan_half_x = tan_half;
            vc.forward[0] = static_cast<float>(fwd.x);
            vc.forward[1] = static_cast<float>(fwd.y);
            vc.forward[2] = static_cast<float>(fwd.z);
            vc.tan_half_y = tan_half;
            vc.right[0] = static_cast<float>(right.x);
            vc.right[1] = static_cast<float>(right.y);
            vc.right[2] = static_cast<float>(right.z);
            vc.z_near = z_near;
            vc.up[0] = static_cast<float>(up.x);
            vc.up[1] = static_cast<float>(up.y);
            vc.up[2] = static_cast<float>(up.z);
            vc.z_far = z_far;
            vc.width = target.resolution;
            vc.height = target.resolution;

            GpuSpotShadowDesc& d = descs[i];
            d = GpuSpotShadowDesc{};
            // Column-major m[col*4 + row] matching bolt_project_pinhole(view, p):
            // clip.x = dot(rel,right)/tan_half, clip.y = -dot(rel,up)/tan_half,
            // clip.z = A*(dot(rel,fwd) - z_near), clip.w = dot(rel,fwd), A = z_far/(z_far-z_near).
            const float th = tan_half;
            d.view_proj[0] = static_cast<float>(right.x) / th;
            d.view_proj[4] = static_cast<float>(right.y) / th;
            d.view_proj[8] = static_cast<float>(right.z) / th;
            d.view_proj[12] = -static_cast<float>(bolt::dot(right, eye)) / th;

            d.view_proj[1] = -static_cast<float>(up.x) / th;
            d.view_proj[5] = -static_cast<float>(up.y) / th;
            d.view_proj[9] = -static_cast<float>(up.z) / th;
            d.view_proj[13] = static_cast<float>(bolt::dot(up, eye)) / th;

            const float a_coef = z_far / (z_far - z_near);
            d.view_proj[2] = a_coef * static_cast<float>(fwd.x);
            d.view_proj[6] = a_coef * static_cast<float>(fwd.y);
            d.view_proj[10] = a_coef * static_cast<float>(fwd.z);
            d.view_proj[14] = -a_coef * (static_cast<float>(bolt::dot(fwd, eye)) + z_near);

            d.view_proj[3] = static_cast<float>(fwd.x);
            d.view_proj[7] = static_cast<float>(fwd.y);
            d.view_proj[11] = static_cast<float>(fwd.z);
            d.view_proj[15] = -static_cast<float>(bolt::dot(fwd, eye));

            d.pos_znear[0] = static_cast<float>(eye.x);
            d.pos_znear[1] = static_cast<float>(eye.y);
            d.pos_znear[2] = static_cast<float>(eye.z);
            d.pos_znear[3] = z_near;
            d.axis_zfar[0] = static_cast<float>(fwd.x);
            d.axis_zfar[1] = static_cast<float>(fwd.y);
            d.axis_zfar[2] = static_cast<float>(fwd.z);
            d.axis_zfar[3] = z_far;
            d.dim_layer_flags[0] = target.resolution;
            d.dim_layer_flags[1] = target.resolution;
            d.dim_layer_flags[2] = i;
            d.dim_layer_flags[3] = 1u;
            d.params[0] = tan_half;
            d.params[1] = tan_half;
            d.params[2] = static_cast<float>(std::cos(static_cast<double>(sp.outer_angle)));
            d.params[3] = static_cast<float>(std::cos(static_cast<double>(sp.inner_angle)));
        }

        target.host_descs = descs;
        std::memcpy(target.desc_buffer.mapped, descs.data(),
                    static_cast<size_t>(sizeof(GpuSpotShadowDesc)) * target.spot_count);

        const uint32_t ntri = gpu_scene.info.triangle_count;
        if (target.opaque_indices.handle == VK_NULL_HANDLE) {
            std::vector<uint32_t> idx;
            if (opaque_tri_indices != nullptr) {
                idx.reserve(opaque_tri_indices->size() * 3);
                for (uint32_t t : *opaque_tri_indices) {
                    if (t < ntri) {
                        idx.push_back(3u * t);
                        idx.push_back(3u * t + 1u);
                        idx.push_back(3u * t + 2u);
                    }
                }
            } else {
                std::vector<GpuTriangleMeta> meta_dl;
                const std::vector<GpuTriangleMeta>* metas = &gpu_scene.host_tri_meta;
                if (metas->size() < ntri && gpu_scene.tri_meta.handle != VK_NULL_HANDLE) {
                    meta_dl.resize(ntri);
                    ctx_.download_buffer(gpu_scene.tri_meta, meta_dl.data(),
                                         static_cast<VkDeviceSize>(ntri) * sizeof(GpuTriangleMeta));
                    metas = &meta_dl;
                }
                std::vector<GpuMaterial> mats_dl;
                std::vector<uint8_t> is_opaque_mat;
                if (!scene.materials.empty()) {
                    is_opaque_mat.resize(scene.materials.size(), 0);
                    for (size_t m = 0; m < scene.materials.size(); ++m) {
                        is_opaque_mat[m] = scene.materials[m].opacity.mode == AlphaMode::OPAQUE ? 1 : 0;
                    }
                } else if (gpu_scene.materials.handle != VK_NULL_HANDLE) {
                    mats_dl.resize(scene.materials.empty() ? gpu_scene.info.material_count : scene.materials.size());
                    if (mats_dl.empty()) mats_dl.resize(1);
                    ctx_.download_buffer(gpu_scene.materials, mats_dl.data(),
                                         static_cast<VkDeviceSize>(mats_dl.size()) * sizeof(GpuMaterial));
                    is_opaque_mat.resize(mats_dl.size(), 0);
                    for (size_t m = 0; m < mats_dl.size(); ++m) {
                        is_opaque_mat[m] = mats_dl[m].opacity_mode == 0 ? 1 : 0;
                    }
                }
                idx.reserve(static_cast<size_t>(ntri) * 3);
                const size_t mcount = is_opaque_mat.size();
                for (uint32_t g = 0; g < ntri && g < metas->size(); ++g) {
                    const int mid = (*metas)[g].material;
                    if (mcount == 0 || (mid >= 0 && static_cast<size_t>(mid) < mcount &&
                                       is_opaque_mat[static_cast<size_t>(mid)] != 0)) {
                        idx.push_back(3u * g);
                        idx.push_back(3u * g + 1u);
                        idx.push_back(3u * g + 2u);
                    }
                }
            }
            target.opaque_index_count = static_cast<uint32_t>(idx.size());
            target.has_non_opaque = (target.opaque_index_count != 3u * ntri);
            if (!idx.empty()) {
                target.opaque_indices = ctx_.create_device_buffer(idx, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
            }
        }

        auto profiler = ctx_.create_profiler(4);
        ctx_.immediate_submit([&](VkCommandBuffer cmd) {
            profiler.reset(cmd);

            for (int pass = 0; pass < 2; ++pass) {
                const uint32_t scope = profiler.begin(cmd, pass == 0 ? "spot_shadow_all" : "spot_shadow_opaque");
                const VkRenderPass rp = lamp_compat_rp_;
                const auto& fbs = pass == 0 ? target.framebuffers_all : target.framebuffers_opaque;
                for (uint32_t i = 0; i < target.spot_count; ++i) {
                    VkClearValue clear{};
                    clear.depthStencil.depth = 1.0f;
                    clear.depthStencil.stencil = 0u;

                    VkRenderPassBeginInfo rp_bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                    rp_bi.renderPass = rp;
                    rp_bi.framebuffer = fbs[i];
                    rp_bi.renderArea.offset = {0, 0};
                    rp_bi.renderArea.extent = {target.resolution, target.resolution};
                    rp_bi.clearValueCount = 1;
                    rp_bi.pClearValues = &clear;
                    vkCmdBeginRenderPass(cmd, &rp_bi, VK_SUBPASS_CONTENTS_INLINE);

                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lamp_pipeline_);
                    const GpuCamera& view = views[std::min<uint32_t>(i, static_cast<uint32_t>(views.size() - 1))];
                    vkCmdPushConstants(cmd, lamp_pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0,
                                       static_cast<uint32_t>(sizeof(GpuCamera)), &view);

                    VkViewport viewport{0.0f, 0.0f, static_cast<float>(target.resolution),
                                        static_cast<float>(target.resolution), 0.0f, 1.0f};
                    VkRect2D scissor{{0, 0}, {target.resolution, target.resolution}};
                    vkCmdSetViewport(cmd, 0, 1, &viewport);
                    vkCmdSetScissor(cmd, 0, 1, &scissor);

                    VkBuffer vbuf = gpu_scene.tri_vertices.handle;
                    VkDeviceSize offset = 0;
                    vkCmdBindVertexBuffers(cmd, 0, 1, &vbuf, &offset);

                    if (i < n_spots) {
                        if (pass == 0) {
                            vkCmdDraw(cmd, ntri * 3u, 1u, 0u, 0u);
                        } else if (target.opaque_index_count > 0) {
                            VkBuffer ibuf = target.opaque_indices.handle;
                            vkCmdBindIndexBuffer(cmd, ibuf, 0, VK_INDEX_TYPE_UINT32);
                            vkCmdDrawIndexed(cmd, target.opaque_index_count, 1u, 0u, 0u, 0u);
                        }
                    }

                    vkCmdEndRenderPass(cmd);
                }
                profiler.end(cmd, scope);
            }
        });

        const auto scopes = profiler.resolve();
        double total_ms = 0.0;
        for (const auto& s : scopes) {
            total_ms += s.milliseconds;
        }
        return total_ms;
    }

    GpuSpotShadowMaps RasterizerGpu::build_spot_shadow_maps(const Scene& scene, const GpuScene& gpu_scene,
                                                            uint32_t resolution,
                                                            double* out_gpu_ms) const {
        const uint32_t spot_count = !scene.spots.empty()
                                        ? static_cast<uint32_t>(scene.spots.size())
                                        : gpu_scene.info.spot_lamp_count;
        if (spot_count == 0) {
            if (out_gpu_ms != nullptr) *out_gpu_ms = 0.0;
            return GpuSpotShadowMaps{};
        }
        GpuSpotShadowMaps maps = create_spot_shadow_maps(spot_count, resolution);
        try {
            const double ms = render_spot_shadow_maps(scene, gpu_scene, maps);
            if (out_gpu_ms != nullptr) *out_gpu_ms = ms;
        } catch (...) {
            destroy_spot_shadow_maps(maps);
            throw;
        }
        return maps;
    }

    void RasterizerGpu::destroy_cell_light_mask(GpuCellLightMask& mask) const {
        ctx_.destroy_buffer(mask.mask_buffer);
        mask.host_masks.clear();
        mask.cell_count = 0;
        mask.area_light_count = 0;
        mask.culled_pair_count = 0;
        mask.build_ms = 0.0;
    }

    GpuCellLightMask RasterizerGpu::build_cell_light_masks(const GpuScene& gpu_scene,
                                                          const std::vector<GpuCellBounds>& cell_bounds,
                                                          uint32_t max_area_lights,
                                                          float plane_eps) const {
        const uint32_t cell_count = gpu_scene.info.cell_count;
        if (cell_count == 0) {
            throw std::invalid_argument("RasterizerGpu::build_cell_light_masks: cell_count is zero");
        }

        const uint32_t ntri = gpu_scene.info.triangle_count;
        std::vector<GpuTriangleMeta> meta_dl;
        const std::vector<GpuTriangleMeta>* metas = &gpu_scene.host_tri_meta;
        if (metas->size() < ntri && ntri > 0 && gpu_scene.tri_meta.handle != VK_NULL_HANDLE) {
            meta_dl.resize(ntri);
            ctx_.download_buffer(gpu_scene.tri_meta, meta_dl.data(),
                                 static_cast<VkDeviceSize>(ntri) * sizeof(GpuTriangleMeta));
            metas = &meta_dl;
        }

        std::vector<uint32_t> cell_tri_list;
        std::vector<uint32_t> cell_tri_ranges(cell_count + 1u, 0u);
        std::vector<GpuCellBounds> bounds(cell_count);
        {
            std::vector<uint32_t> counts(cell_count, 0u);
            for (uint32_t g = 0; g < ntri && g < metas->size(); ++g) {
                const int32_t c = (*metas)[g].cell;
                if (c >= 0 && static_cast<uint32_t>(c) < cell_count) {
                    ++counts[static_cast<size_t>(c)];
                }
            }
            for (uint32_t c = 0; c < cell_count; ++c) {
                cell_tri_ranges[c + 1u] = cell_tri_ranges[c] + counts[c];
            }
            cell_tri_list.resize(cell_tri_ranges[cell_count]);
            std::vector<uint32_t> cursor = cell_tri_ranges;
            std::vector<float> lo(cell_count * 3u, 1e30f), hi(cell_count * 3u, -1e30f);
            std::vector<uint8_t> has_tri(cell_count, 0);
            for (uint32_t g = 0; g < ntri && g < metas->size(); ++g) {
                const GpuTriangleMeta& tm = (*metas)[g];
                const int32_t c = tm.cell;
                if (c < 0 || static_cast<uint32_t>(c) >= cell_count) {
                    continue;
                }
                const size_t ci = static_cast<size_t>(c);
                cell_tri_list[cursor[ci]++] = g;
                const float* ps[3] = {tm.p0, tm.p1, tm.p2};
                for (int k = 0; k < 3; ++k) {
                    for (int a = 0; a < 3; ++a) {
                        lo[ci * 3u + a] = std::min(lo[ci * 3u + a], ps[k][a]);
                        hi[ci * 3u + a] = std::max(hi[ci * 3u + a], ps[k][a]);
                    }
                }
                has_tri[ci] = 1;
            }
            for (uint32_t c = 0; c < cell_count; ++c) {
                if (has_tri[c]) {
                    for (int a = 0; a < 3; ++a) {
                        bounds[c].aabb_min[a] = lo[c * 3u + a];
                        bounds[c].aabb_max[a] = hi[c * 3u + a];
                    }
                    bounds[c].aabb_min[3] = 1.0f;
                }
            }
        }
        if (cell_bounds.size() >= cell_count) {
            for (uint32_t c = 0; c < cell_count; ++c) {
                bounds[c] = cell_bounds[c];
            }
        }

        uint32_t n_area = std::min(gpu_scene.info.area_light_count, max_area_lights);
        std::vector<GpuAreaLight> host_area_lights;
        GpuBuffer temp_area_buf{};
        if (gpu_scene.area_lights.handle == VK_NULL_HANDLE) {
            int32_t max_li = -1;
            for (const GpuTriangleMeta& tm : *metas) {
                max_li = std::max(max_li, tm.light_idx);
            }
            if (n_area == 0 && max_li >= 0) {
                n_area = std::min<uint32_t>(static_cast<uint32_t>(max_li) + 1u, max_area_lights);
            }
            if (n_area > 0) {
                host_area_lights.assign(n_area, GpuAreaLight{});
                for (size_t k = 0; k < n_area; ++k) {
                    host_area_lights[k].tri_idx = -1;
                }
                for (uint32_t g = 0; g < ntri && g < metas->size(); ++g) {
                    const int32_t li = (*metas)[g].light_idx;
                    if (li >= 0 && static_cast<uint32_t>(li) < n_area) {
                        host_area_lights[static_cast<size_t>(li)].tri_idx = static_cast<int32_t>(g);
                        host_area_lights[static_cast<size_t>(li)].cell = (*metas)[g].cell;
                    }
                }
            }
        }

        GpuCellLightMask out;
        out.cell_count = cell_count;
        out.area_light_count = n_area;
        out.mask_buffer = ctx_.create_buffer(
            static_cast<VkDeviceSize>(cell_count) * 8u,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        const bool use_gpu = cell_light_pipe_.pipeline != VK_NULL_HANDLE &&
                             gpu_scene.tri_meta.handle != VK_NULL_HANDLE &&
                             (!metas->empty() || ntri == 0) &&
                             (gpu_scene.area_lights.handle != VK_NULL_HANDLE || !host_area_lights.empty() || n_area == 0);

        if (use_gpu) {
            GpuBuffer b_bounds{};
            GpuBuffer b_list{};
            GpuBuffer b_ranges{};
            try {
                b_bounds = ctx_.create_device_buffer(bounds, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                b_list = ctx_.create_device_buffer(cell_tri_list, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                b_ranges = ctx_.create_device_buffer(cell_tri_ranges, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                if (!host_area_lights.empty()) {
                    temp_area_buf = ctx_.create_device_buffer(host_area_lights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                }
                const GpuBuffer& area_buf = gpu_scene.area_lights.handle != VK_NULL_HANDLE
                                                ? gpu_scene.area_lights
                                                : temp_area_buf;

                const VkBuffer bufs[16] = {
                    VK_NULL_HANDLE,               // 0: AS
                    gpu_scene.tri_meta.handle,    // 1: tris
                    area_buf.handle != VK_NULL_HANDLE ? area_buf.handle : dummy_ssbo_.handle,  // 2: area_lights
                    gpu_scene.materials.handle != VK_NULL_HANDLE ? gpu_scene.materials.handle : dummy_ssbo_.handle,
                    gpu_scene.textures.handle != VK_NULL_HANDLE ? gpu_scene.textures.handle : dummy_ssbo_.handle,
                    gpu_scene.texels.handle != VK_NULL_HANDLE ? gpu_scene.texels.handle : dummy_ssbo_.handle,
                    gpu_scene.cell_tri_offset.handle != VK_NULL_HANDLE ? gpu_scene.cell_tri_offset.handle
                                                                       : dummy_ssbo_.handle,
                    gpu_scene.spot_lamps.handle != VK_NULL_HANDLE ? gpu_scene.spot_lamps.handle : dummy_ssbo_.handle,
                    VK_NULL_HANDLE, VK_NULL_HANDLE,  // 8, 9: samplers
                    b_bounds.handle, b_list.handle, b_ranges.handle, dummy_ssbo_.handle,
                    VK_NULL_HANDLE,               // 14: vis_img
                    out.mask_buffer.handle        // 15: out_data
                };
                VkDescriptorBufferInfo binfo[16]{};
                for (int i = 0; i < 16; ++i) {
                    binfo[i].buffer = bufs[i];
                    binfo[i].offset = 0;
                    binfo[i].range = VK_WHOLE_SIZE;
                }

                VkDescriptorImageInfo img8{};
                img8.sampler = dummy_sampler_;
                img8.imageView = dummy_depth_array_.view;
                img8.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                VkDescriptorImageInfo img9 = img8;
                VkDescriptorImageInfo img_vis{};
                img_vis.sampler = VK_NULL_HANDLE;
                img_vis.imageView = dummy_vis_image_.view;
                img_vis.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

                VkAccelerationStructureKHR as_h = gpu_scene.scene_tlas.handle != VK_NULL_HANDLE
                                                      ? gpu_scene.scene_tlas.handle
                                                      : fallback_tlas_.handle;
                VkWriteDescriptorSetAccelerationStructureKHR as_w{
                    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
                as_w.accelerationStructureCount = 1;
                as_w.pAccelerationStructures = &as_h;

                VkWriteDescriptorSet writes[16]{};
                for (int i = 0; i < 16; ++i) {
                    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    writes[i].dstSet = cell_light_pipe_.desc_set;
                    writes[i].dstBinding = static_cast<uint32_t>(i);
                    writes[i].descriptorCount = 1;
                }
                writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
                writes[0].pNext = &as_w;
                for (int i : {1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 15}) {
                    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    writes[i].pBufferInfo = &binfo[i];
                }
                writes[8].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                writes[8].pImageInfo = &img8;
                writes[9].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                writes[9].pImageInfo = &img9;
                writes[14].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                writes[14].pImageInfo = &img_vis;
                vkUpdateDescriptorSets(ctx_.device(), 16, writes, 0, nullptr);

                CellLightPush push{};
                push.mode = 0;
                push.cell_count = cell_count;
                push.area_light_count = n_area;
                push.plane_eps = plane_eps;
                push.scene_radius = gpu_scene.info.scene_radius > 0.0f ? gpu_scene.info.scene_radius : 1.0f;

                auto profiler = ctx_.create_profiler(2);
                ctx_.immediate_submit([&](VkCommandBuffer cmd) {
                    profiler.reset(cmd);
                    vkCmdFillBuffer(cmd, out.mask_buffer.handle, 0, VK_WHOLE_SIZE, 0u);

                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                    mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                    const uint32_t scope = profiler.begin(cmd, "cell_light_mask");

                    if (push.area_light_count > 0u) {
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cell_light_pipe_.pipeline);
                        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cell_light_pipe_.layout, 0, 1,
                                                &cell_light_pipe_.desc_set, 0, nullptr);
                        vkCmdPushConstants(cmd, cell_light_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                           static_cast<uint32_t>(sizeof(CellLightPush)), &push);
                        const uint32_t work_items = cell_count * std::min<uint32_t>(push.area_light_count, 64u);
                        vkCmdDispatch(cmd, (work_items + 63u) / 64u, 1u, 1u);
                    }

                    VkBufferMemoryBarrier bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                    bb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                    bb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
                    bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    bb.buffer = out.mask_buffer.handle;
                    bb.offset = 0;
                    bb.size = VK_WHOLE_SIZE;
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 0,
                                         nullptr, 1, &bb, 0, nullptr);

                    profiler.end(cmd, scope);
                });
                const auto scopes = profiler.resolve();
                out.build_ms = scopes.empty() ? 0.0 : scopes[0].milliseconds;

                std::vector<uint32_t> raw(static_cast<size_t>(cell_count) * 2u, 0u);
                ctx_.download_buffer(out.mask_buffer, raw.data(), static_cast<VkDeviceSize>(cell_count) * 8u);
                out.host_masks.resize(cell_count, 0u);
                out.culled_pair_count = 0;
                const uint32_t n_lights = std::min<uint32_t>(n_area, 64u);
                for (uint32_t c = 0; c < cell_count; ++c) {
                    const uint64_t m = static_cast<uint64_t>(raw[2u * c]) |
                                       (static_cast<uint64_t>(raw[2u * c + 1u]) << 32u);
                    out.host_masks[c] = m;
                    for (uint32_t i = 0; i < n_lights; ++i) {
                        if (((m >> i) & 1ull) == 0ull) {
                            ++out.culled_pair_count;
                        }
                    }
                }
            } catch (...) {
                ctx_.destroy_buffer(b_bounds);
                ctx_.destroy_buffer(b_list);
                ctx_.destroy_buffer(b_ranges);
                ctx_.destroy_buffer(temp_area_buf);
                destroy_cell_light_mask(out);
                throw;
            }
            ctx_.destroy_buffer(b_bounds);
            ctx_.destroy_buffer(b_list);
            ctx_.destroy_buffer(b_ranges);
            ctx_.destroy_buffer(temp_area_buf);
            return out;
        }

        // CPU fallback (devices without rayQuery / compute pipeline): identical exact analytical rules.
        const auto t0 = std::chrono::steady_clock::now();
        if (gpu_scene.area_lights.handle != VK_NULL_HANDLE && n_area > 0) {
            host_area_lights.resize(n_area);
            ctx_.download_buffer(gpu_scene.area_lights, host_area_lights.data(),
                                 static_cast<VkDeviceSize>(n_area) * sizeof(GpuAreaLight));
        }
        out.host_masks.assign(cell_count, 0ull);
        const uint32_t n_lights = std::min<uint32_t>(n_area, 64u);
        std::vector<uint32_t> out_words(static_cast<size_t>(cell_count) * 2u, 0u);
        for (uint32_t c = 0; c < cell_count; ++c) {
            uint64_t m = 0;
            for (uint32_t i = 0; i < n_lights; ++i) {
                bool keep = true;
                const int32_t lt_idx = i < host_area_lights.size() ? host_area_lights[i].tri_idx : -1;
                if (lt_idx >= 0 && lt_idx < static_cast<int32_t>(ntri) && lt_idx < static_cast<int32_t>(metas->size())) {
                    const GpuTriangleMeta& ltm = (*metas)[static_cast<size_t>(lt_idx)];
                    Vec3 lp0{ltm.p0[0], ltm.p0[1], ltm.p0[2]};
                    Vec3 lp1{ltm.p1[0], ltm.p1[1], ltm.p1[2]};
                    Vec3 lp2{ltm.p2[0], ltm.p2[1], ltm.p2[2]};
                    Vec3 lnr = bolt::cross(lp1 - lp0, lp2 - lp0);
                    const Real ln2 = bolt::dot(lnr, lnr);
                    if (ln2 > 1e-24f) {
                        Vec3 ln = bolt::normalize(lnr);
                        const bool two_sided_l = (ltm.flags & 1) != 0;
                        bool plane_cull = false;
                        if (!two_sided_l && bounds[c].aabb_min[3] > 0.5f) {
                            Vec3 lo{bounds[c].aabb_min[0], bounds[c].aabb_min[1], bounds[c].aabb_min[2]};
                            Vec3 hi{bounds[c].aabb_max[0], bounds[c].aabb_max[1], bounds[c].aabb_max[2]};
                            float max_d = -1e30f;
                            for (int k = 0; k < 8; ++k) {
                                Vec3 v{(k & 1) ? hi.x : lo.x, (k & 2) ? hi.y : lo.y, (k & 4) ? hi.z : lo.z};
                                max_d = std::max(max_d, static_cast<float>(bolt::dot(ln, v - lp0)));
                            }
                            plane_cull = (max_d <= plane_eps);
                        }
                        bool tri_cull = false;
                        if (!plane_cull) {
                            const uint32_t b = cell_tri_ranges[c], e = cell_tri_ranges[c + 1u];
                            if (e > b) {
                                tri_cull = true;
                                for (uint32_t k = b; k < e; ++k) {
                                    const GpuTriangleMeta& tm = (*metas)[cell_tri_list[k]];
                                    if ((tm.flags & 1) != 0) {
                                        tri_cull = false;
                                        break;
                                    }
                                    Vec3 n{tm.geo_n[0], tm.geo_n[1], tm.geo_n[2]};
                                    Vec3 tp0{tm.p0[0], tm.p0[1], tm.p0[2]};
                                    float md = static_cast<float>(std::max(bolt::dot(n, lp0 - tp0),
                                                                          std::max(bolt::dot(n, lp1 - tp0),
                                                                                   bolt::dot(n, lp2 - tp0))));
                                    if (md > plane_eps) {
                                        tri_cull = false;
                                        break;
                                    }
                                }
                            }
                        }
                        keep = !(plane_cull || tri_cull);
                    }
                }
                if (keep) m |= (1ull << i);
            }
            out.host_masks[c] = m;
            out_words[2u * c] = static_cast<uint32_t>(m & 0xFFFFFFFFull);
            out_words[2u * c + 1u] = static_cast<uint32_t>((m >> 32u) & 0xFFFFFFFFull);
        }
        ctx_.upload_buffer(out.mask_buffer, out_words.data(), static_cast<VkDeviceSize>(cell_count) * 8u);
        const auto t1 = std::chrono::steady_clock::now();
        out.build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out.culled_pair_count = 0;
        for (uint32_t c = 0; c < cell_count; ++c) {
            for (uint32_t i = 0; i < n_lights; ++i) {
                if (((out.host_masks[c] >> i) & 1ull) == 0ull) ++out.culled_pair_count;
            }
        }
        return out;
    }

}  // namespace bolt::vk
