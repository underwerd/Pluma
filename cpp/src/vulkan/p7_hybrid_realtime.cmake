# Unified Step 7 real-time hybrid game-engine GI demo:
# Amortized U8 Pluma GI + ReSTIR DI + Dynamic Articulated/Deforming Actor + g=1 SVGF/TAA.
if(TARGET bolt_vulkan_amortized AND TARGET bolt_vulkan_restir AND TARGET bolt_vulkan_actor
   AND TARGET bolt_vulkan_denoiser AND TARGET bolt_vulkan_snapshot)
    add_executable(vk_hybrid_realtime "${BOLT_ROOT}/apps/vulkan/vk_hybrid_realtime.cpp")
    bolt_vk_configure(vk_hybrid_realtime)
    target_link_libraries(vk_hybrid_realtime PRIVATE
                          bolt_vulkan_amortized
                          bolt_vulkan_restir
                          bolt_vulkan_actor
                          bolt_vulkan_denoiser
                          bolt_vulkan_snapshot
                          bolt_backend_frame_fp32
                          bolt_backend_pencil_fp32
                          bolt_backend_lamp_fp32
                          bolt_frontend_formula_fp32
                          bolt_frontend_triangles_fp32
                          bolt_frontend_empty_fp32
                          bolt_frontend_handmade_fp32
                          bolt_io_fp32)
endif()
