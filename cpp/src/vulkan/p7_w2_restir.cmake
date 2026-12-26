add_library(bolt_vulkan_restir STATIC "${BOLT_ROOT}/src/vulkan/hybrid_restir_di.cpp")
bolt_vk_configure(bolt_vulkan_restir)
target_link_libraries(bolt_vulkan_restir PUBLIC bolt_vulkan_scene bolt_vulkan_raster)

# Keep slow reference loops and the Flight descriptor layout out of all four production passes.
set(restir_ref "${BOLT_VK_SHADER_OUT_DIR}/hybrid_restir_reference.spv")
set(restir_shade "${BOLT_VK_SHADER_SRC_DIR}/hybrid_restir_shade.comp")
add_custom_command(
    OUTPUT "${restir_ref}"
    COMMAND "${BOLT_GLSLC}" --target-env=vulkan1.3 -O -DRESTIR_REFERENCE -I "${BOLT_VK_SHADER_SRC_DIR}"
            "${restir_shade}" -o "${restir_ref}"
    COMMAND "${BOLT_SPIRV_VAL}" --target-env vulkan1.3 "${restir_ref}"
    DEPENDS "${restir_shade}" ${BOLT_VK_GLSL_HEADERS}
    VERBATIM)
add_custom_target(bolt_restir_reference_shader DEPENDS "${restir_ref}")
add_executable(vk_hybrid_restir_check "${BOLT_ROOT}/apps/vulkan/vk_hybrid_restir_check.cpp")
bolt_vk_configure(vk_hybrid_restir_check)
target_link_libraries(vk_hybrid_restir_check PRIVATE bolt_vulkan_restir)
add_dependencies(vk_hybrid_restir_check bolt_restir_reference_shader)
