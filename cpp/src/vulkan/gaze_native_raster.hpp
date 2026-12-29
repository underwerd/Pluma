// Vertex pulling over the device-selected cell ranges. The depth attachment,
// render pass and fragment ABI are shared with the Flight camera.
#pragma once

#include "bolt/vulkan/raster_gpu.hpp"

namespace bolt::vk::native {
    struct CameraPass {
        const VkContext& ctx;
        RasterizerGpu raster;
        GpuVisibilityBuffer vis{};
        VkPipeline pipeline{};
        VkPipelineLayout layout{};

        explicit CameraPass(const VkContext& context) : ctx(context), raster(ctx) {}
        CameraPass(const CameraPass&) = delete;
        CameraPass& operator=(const CameraPass&) = delete;
        ~CameraPass() {
            vkDestroyPipeline(ctx.device(), pipeline, nullptr);
            vkDestroyPipelineLayout(ctx.device(), layout, nullptr);
            raster.destroy_visibility_buffer(vis);
        }
        void init(uint32_t width, uint32_t height, VkDescriptorSetLayout set) {
            vis = raster.create_visibility_buffer(width, height);
            VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(GpuCamera)};
            VkPipelineLayoutCreateInfo l{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            l.setLayoutCount = 1;
            l.pSetLayouts = &set;
            l.pushConstantRangeCount = 1;
            l.pPushConstantRanges = &range;
            BOLT_VK_CHECK(vkCreatePipelineLayout(ctx.device(), &l, nullptr, &layout));
            VkPipelineShaderStageCreateInfo stages[2]{};
            for (int i = 0; i < 2; ++i) {
                stages[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                stages[i].stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT;
                stages[i].pName = "main";
            }
            stages[0].module = ctx.load_shader_module(VkContext::shader_path("gaze_native_camera.vert.spv"));
            try {
                stages[1].module = ctx.load_shader_module(VkContext::shader_path("camera_vis.frag.spv"));
            } catch (...) {
                vkDestroyShaderModule(ctx.device(), stages[0].module, nullptr);
                throw;
            }
            VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo assembly{
                VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
            assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            VkViewport viewport{0, 0, Real(width), Real(height), 0, 1};
            VkRect2D scissor{{0, 0}, {width, height}};
            VkPipelineViewportStateCreateInfo view{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
            view.viewportCount = view.scissorCount = 1;
            view.pViewports = &viewport;
            view.pScissors = &scissor;
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.lineWidth = 1;
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
            ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
            VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            depth.depthTestEnable = depth.depthWriteEnable = VK_TRUE;
            depth.depthCompareOp = VK_COMPARE_OP_LESS;
            VkPipelineColorBlendAttachmentState attachment{};
            attachment.colorWriteMask = 15;
            VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            blend.attachmentCount = 1;
            blend.pAttachments = &attachment;
            VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            ci.stageCount = 2;
            ci.pStages = stages;
            ci.pVertexInputState = &input;
            ci.pInputAssemblyState = &assembly;
            ci.pViewportState = &view;
            ci.pRasterizationState = &rs;
            ci.pMultisampleState = &ms;
            ci.pDepthStencilState = &depth;
            ci.pColorBlendState = &blend;
            ci.layout = layout;
            ci.renderPass = vis.render_pass;
            auto result = vkCreateGraphicsPipelines(ctx.device(), VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline);
            for (auto& stage : stages) {
                vkDestroyShaderModule(ctx.device(), stage.module, nullptr);
            }
            BOLT_VK_CHECK(result);
        }
        void draw(VkCommandBuffer cmd, VkDescriptorSet set, VkBuffer indirect, const GpuCamera& camera) const {
            VkClearValue values[2]{};
            values[0].color.uint32[0] = values[0].color.uint32[1] = UINT32_MAX;
            values[1].depthStencil.depth = 1;
            VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            begin.renderPass = vis.render_pass;
            begin.framebuffer = vis.framebuffer;
            begin.renderArea.extent = {vis.width, vis.height};
            begin.clearValueCount = 2;
            begin.pClearValues = values;
            vkCmdBeginRenderPass(cmd, &begin, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
            vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(camera), &camera);
            vkCmdDrawIndirect(cmd, indirect, 0, 1, sizeof(VkDrawIndirectCommand));
            vkCmdEndRenderPass(cmd);
        }
    };
}  // namespace bolt::vk::native
