# Phase 3 P3-W4: GPU Empty-Space Transport Builder + Multi-Scene SpectraSim Workload Profiler.
# Self-contained target logic so src/vulkan/CMakeLists.txt only needs one include line at its end.
if(TARGET bolt_vulkan_scene AND TARGET bolt_vulkan_solve AND TARGET bolt_vulkan_raster
   AND TARGET bolt_vulkan_read AND TARGET bolt_vulkan_pathtrace)
    # Optimized SPIR-V (-O) keeps rayQuery loops free of local-memory bloat (same pattern as pathtrace_opt.spv).
    set(BOLT_TB_OPT_SPV "${CMAKE_BINARY_DIR}/shaders/transport_build_opt.spv")
    add_custom_command(
        OUTPUT "${BOLT_TB_OPT_SPV}"
        COMMAND "${BOLT_GLSLC}" --target-env=vulkan1.3 -O -I "${BOLT_VK_SHADER_SRC_DIR}"
                "${BOLT_ROOT}/shaders/vulkan/transport_build.comp" -o "${BOLT_TB_OPT_SPV}"
        COMMAND "${BOLT_SPIRV_VAL}" --target-env vulkan1.3 "${BOLT_TB_OPT_SPV}"
        DEPENDS "${BOLT_ROOT}/shaders/vulkan/transport_build.comp" ${BOLT_VK_GLSL_HEADERS}
        COMMENT "Compiling & validating optimized transport_build.comp SPIR-V (-O)"
        VERBATIM
    )
    add_custom_target(bolt_vk_transport_shader DEPENDS "${BOLT_TB_OPT_SPV}")

    add_library(bolt_vulkan_transport STATIC "${BOLT_ROOT}/src/vulkan/transport_gpu.cpp")
    bolt_vk_configure(bolt_vulkan_transport)
    target_link_libraries(bolt_vulkan_transport PUBLIC bolt_vulkan_solve bolt_vulkan_scene bolt_vulkan_core
                          bolt_backend_assembly_fp32 bolt_backend_solve_fp32)
    add_dependencies(bolt_vulkan_transport bolt_vk_transport_shader)

    if(TARGET vk_read_scene)
        target_link_libraries(vk_read_scene PRIVATE bolt_vulkan_transport)
        add_dependencies(vk_read_scene bolt_vk_transport_shader)
    endif()

    add_executable(vk_arch_profile "${BOLT_ROOT}/apps/vulkan/vk_arch_profile.cpp")
    bolt_vk_configure(vk_arch_profile)
    target_link_libraries(vk_arch_profile PRIVATE bolt_vulkan_transport bolt_vulkan_pathtrace
                          bolt_vulkan_read bolt_vulkan_raster bolt_vulkan_solve bolt_vulkan_scene
                          bolt_vulkan_core bolt_backend_solve_fp32 bolt_backend_lamp_fp32
                          bolt_backend_assembly_fp32 bolt_backend_carry_fp32 bolt_backend_channels_fp32
                          bolt_backend_empty_fp32 bolt_backend_interface_fp32 bolt_backend_read_fp32
                          bolt_backend_frame_fp32 bolt_backend_pencil_fp32 bolt_frontend_formula_fp32
                          bolt_frontend_triangles_fp32 bolt_frontend_empty_fp32 bolt_frontend_handmade_fp32
                          bolt_io_fp32 bolt_scene_fp32 bolt_unified_fp32 bolt_core_fp32)
    add_dependencies(vk_arch_profile bolt_vk_transport_shader bolt_vk_pathtrace_shader bolt_vk_shaders)
endif()
