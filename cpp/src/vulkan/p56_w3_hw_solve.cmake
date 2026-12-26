# The Vulkan shader target already compiles and validates every .comp source.
if(TARGET bolt_vulkan_solve AND EXISTS "${BOLT_ROOT}/apps/vulkan/vk_hw_bottleneck_solve.cpp")
    add_executable(vk_hw_bottleneck_solve "${BOLT_ROOT}/apps/vulkan/vk_hw_bottleneck_solve.cpp")
    bolt_vk_configure(vk_hw_bottleneck_solve)
    target_link_libraries(vk_hw_bottleneck_solve PRIVATE bolt_vulkan_solve bolt_backend_lamp_fp32
                          bolt_frontend_formula_fp32 bolt_frontend_triangles_fp32 bolt_frontend_empty_fp32
                          bolt_frontend_handmade_fp32 bolt_io_fp32 bolt_scene_fp32)
endif()
