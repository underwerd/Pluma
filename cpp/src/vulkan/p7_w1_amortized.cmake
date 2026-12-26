if(TARGET bolt_vulkan_read)
    # The default variant and the patch shader are covered by bolt_vk_shaders.
    set(hybrid_source "${BOLT_VK_SHADER_SRC_DIR}/hybrid_solve_u8.comp")
    set(hybrid_variants)
    foreach(mode IN ITEMS pack vector)
        string(TOUPPER "${mode}" define)
        set(output "${BOLT_VK_SHADER_OUT_DIR}/hybrid_${mode}.comp.spv")
        add_custom_command(OUTPUT "${output}"
            COMMAND "${BOLT_GLSLC}" --target-env=vulkan1.3 -O "-DBOLT_HYBRID_${define}"
                    "${hybrid_source}" -o "${output}"
            COMMAND "${BOLT_SPIRV_VAL}" --target-env vulkan1.3 "${output}"
            DEPENDS "${hybrid_source}"
            VERBATIM)
        list(APPEND hybrid_variants "${output}")
    endforeach()
    add_library(bolt_vulkan_amortized STATIC "${BOLT_ROOT}/src/vulkan/hybrid_amortized_solve.cpp" ${hybrid_variants})
    bolt_vk_configure(bolt_vulkan_amortized)
    target_link_libraries(bolt_vulkan_amortized PUBLIC bolt_vulkan_read)

    if(TARGET bolt_vulkan_snapshot AND EXISTS "${BOLT_ROOT}/apps/vulkan/vk_hybrid_amortized_check.cpp")
        add_executable(vk_hybrid_amortized_check "${BOLT_ROOT}/apps/vulkan/vk_hybrid_amortized_check.cpp")
        bolt_vk_configure(vk_hybrid_amortized_check)
        target_link_libraries(vk_hybrid_amortized_check PRIVATE bolt_vulkan_amortized bolt_vulkan_snapshot
                              bolt_backend_pencil_fp32 bolt_frontend_formula_fp32 bolt_frontend_triangles_fp32
                              bolt_frontend_empty_fp32 bolt_frontend_handmade_fp32 bolt_io_fp32)
    endif()
endif()
