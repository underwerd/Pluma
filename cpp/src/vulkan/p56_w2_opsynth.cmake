add_library(bolt_vulkan_opsynth STATIC
            "${BOLT_ROOT}/src/vulkan/operator_synth_gpu.cpp"
            "${BOLT_ROOT}/src/vulkan/gaze_sources_gpu.cpp")
bolt_vk_configure(bolt_vulkan_opsynth)
target_link_libraries(bolt_vulkan_opsynth PUBLIC bolt_vulkan_opbuild bolt_vulkan_gaze)

add_executable(vk_operator_synth_check "${BOLT_ROOT}/apps/vulkan/vk_operator_synth_check.cpp")
bolt_vk_configure(vk_operator_synth_check)
target_link_libraries(vk_operator_synth_check PRIVATE bolt_vulkan_opsynth bolt_vulkan_read
                      bolt_backend_pencil_fp32 bolt_backend_lamp_fp32 bolt_frontend_empty_fp32
                      bolt_frontend_handmade_fp32 bolt_io_fp32)
