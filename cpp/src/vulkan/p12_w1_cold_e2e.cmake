# Keep the cold-frame implementation local to the two static readers.
add_library(bolt_vulkan_cold STATIC "${BOLT_ROOT}/src/vulkan/cold_sources_gpu.cpp")
bolt_vk_configure(bolt_vulkan_cold)
target_link_libraries(bolt_vulkan_cold PUBLIC bolt_vulkan_operator_full bolt_vulkan_transport bolt_backend_lamp_fp32)
target_link_libraries(vk_operator_full_check PRIVATE bolt_vulkan_cold)
if(TARGET vk_read_scene)
    target_link_libraries(vk_read_scene PRIVATE bolt_vulkan_cold)
endif()
