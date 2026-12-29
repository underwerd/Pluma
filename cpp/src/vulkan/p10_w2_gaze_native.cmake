add_library(bolt_vulkan_gaze_native STATIC
            "${BOLT_ROOT}/src/vulkan/gaze_native_gpu.cpp"
            "${BOLT_ROOT}/src/vulkan/gaze_native_provider.cpp")
bolt_vk_configure(bolt_vulkan_gaze_native)
target_link_libraries(bolt_vulkan_gaze_native PUBLIC bolt_vulkan_read bolt_backend_gaze_fp32
                      bolt_vulkan_operator_full)

add_executable(vk_gaze_native "${BOLT_ROOT}/apps/vulkan/vk_gaze_native.cpp")
bolt_vk_configure(vk_gaze_native)
target_link_libraries(vk_gaze_native PRIVATE bolt_vulkan_gaze_native bolt_backend_fused_fp32
                      bolt_backend_pencil_fp32 bolt_backend_lamp_fp32 bolt_backend_empty_fp32
                      bolt_frontend_triangles_fp32 bolt_frontend_formula_fp32 bolt_frontend_group_fp32
                      bolt_frontend_handmade_fp32 bolt_frontend_empty_fp32 bolt_io_fp32)
