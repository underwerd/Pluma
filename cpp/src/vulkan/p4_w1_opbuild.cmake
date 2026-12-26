add_library(bolt_vulkan_opbuild STATIC "${BOLT_ROOT}/src/vulkan/operator_build_gpu.cpp")
bolt_vk_configure(bolt_vulkan_opbuild)
target_link_libraries(bolt_vulkan_opbuild PUBLIC bolt_vulkan_scene bolt_frontend_formula_fp32)

add_executable(vk_operator_build_check "${BOLT_ROOT}/apps/vulkan/vk_operator_build_check.cpp")
bolt_vk_configure(vk_operator_build_check)
target_link_libraries(vk_operator_build_check PRIVATE bolt_vulkan_opbuild bolt_vulkan_solve
                      bolt_backend_gaze_fp32 bolt_backend_frame_fp32 bolt_backend_lamp_fp32
                      bolt_frontend_triangles_fp32 bolt_frontend_empty_fp32 bolt_frontend_handmade_fp32
                      bolt_io_fp32)
