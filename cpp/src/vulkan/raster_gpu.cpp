#include "bolt/vulkan/raster_gpu.hpp"

#include <algorithm>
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

    }  // namespace

    RasterizerGpu::RasterizerGpu(const VkContext& ctx) : ctx_(ctx) {
        VkDevice device = ctx_.device();
        auto cleanup = [&]() {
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
            lamp_deps[0].srcStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
            lamp_deps[0].dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
            lamp_deps[0].srcAccessMask = 0;
            lamp_deps[0].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

            lamp_deps[1].srcSubpass = 0;
            lamp_deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
            lamp_deps[1].srcStageMask = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            lamp_deps[1].dstStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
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
        } catch (...) {
            cleanup();
            throw;
        }
    }

    RasterizerGpu::~RasterizerGpu() {
        VkDevice device = ctx_.device();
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

}  // namespace bolt::vk
