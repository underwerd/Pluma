if(TARGET bolt_vulkan_scene AND TARGET bolt_vulkan_raster)
    add_library(bolt_vulkan_denoiser STATIC "${BOLT_ROOT}/src/vulkan/hybrid_denoiser.cpp")
    bolt_vk_configure(bolt_vulkan_denoiser)
    target_link_libraries(bolt_vulkan_denoiser PUBLIC bolt_vulkan_scene bolt_vulkan_raster)
endif()

if(TARGET bolt_vulkan_denoiser AND TARGET bolt_vulkan_snapshot AND TARGET bolt_vulkan_pathtrace
   AND EXISTS "${BOLT_ROOT}/apps/vulkan/vk_hybrid_denoiser_check.cpp")
    add_executable(vk_hybrid_denoiser_check "${BOLT_ROOT}/apps/vulkan/vk_hybrid_denoiser_check.cpp")
    bolt_vk_configure(vk_hybrid_denoiser_check)
    target_link_libraries(vk_hybrid_denoiser_check PRIVATE bolt_vulkan_denoiser bolt_vulkan_snapshot
                          bolt_vulkan_pathtrace bolt_backend_pencil_fp32 bolt_frontend_formula_fp32
                          bolt_frontend_triangles_fp32 bolt_frontend_empty_fp32 bolt_frontend_handmade_fp32
                          bolt_io_fp32)
endif()
