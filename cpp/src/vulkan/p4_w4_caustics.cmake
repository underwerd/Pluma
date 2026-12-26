if(TARGET bolt_vulkan_read)
    # caustics_eval is also an include, so set the compute stage and GLSL version here.
    set(projection_spv "${BOLT_VK_SHADER_OUT_DIR}/caustics_project.comp.spv")
    add_custom_command(
        OUTPUT "${projection_spv}"
        COMMAND "${BOLT_GLSLC}" --target-env=vulkan1.3 -std=460 -fshader-stage=compute -O
                -DBOLT_PROJECT_PLACES=1 -I "${BOLT_VK_SHADER_SRC_DIR}"
                "${BOLT_VK_SHADER_SRC_DIR}/caustics_eval.glsl" -o "${projection_spv}"
        COMMAND "${BOLT_SPIRV_VAL}" --target-env vulkan1.3 "${projection_spv}"
        DEPENDS ${BOLT_VK_GLSL_HEADERS}
        COMMENT "Compiling & validating Flight caustic projection"
        VERBATIM
    )
    add_custom_target(bolt_vk_caustics_shader DEPENDS "${projection_spv}")
    add_dependencies(bolt_vulkan_read bolt_vk_caustics_shader)
    target_sources(bolt_vulkan_read PRIVATE "${BOLT_ROOT}/src/vulkan/caustics_gpu.cpp")
    target_link_libraries(bolt_vulkan_read PUBLIC bolt_backend_lamp_fp32)
    if(TARGET bolt_vulkan_pathtrace)
        add_executable(vk_caustic_check "${BOLT_ROOT}/apps/vulkan/vk_caustic_check.cpp")
        bolt_vk_configure(vk_caustic_check)
        target_link_libraries(vk_caustic_check PRIVATE bolt_vulkan_read bolt_vulkan_pathtrace
                              bolt_backend_pencil_fp32 bolt_frontend_formula_fp32 bolt_frontend_triangles_fp32
                              bolt_frontend_empty_fp32 bolt_frontend_handmade_fp32 bolt_io_fp32)
    endif()
endif()
