target_sources(bolt_vulkan_solve PRIVATE "${BOLT_ROOT}/src/vulkan/adaptive_k_matrix.cpp")
target_sources(bolt_vulkan_operator_full PRIVATE "${BOLT_ROOT}/src/vulkan/adaptive_k_counts.cpp")

add_executable(vk_adaptive_k_check "${BOLT_ROOT}/apps/vulkan/vk_adaptive_k_check.cpp")
bolt_vk_configure(vk_adaptive_k_check)
target_link_libraries(vk_adaptive_k_check PRIVATE bolt_vulkan_operator_full bolt_vulkan_read
                      bolt_backend_lamp_fp32 bolt_frontend_empty_fp32 bolt_frontend_handmade_fp32 bolt_io_fp32)
