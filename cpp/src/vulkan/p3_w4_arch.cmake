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
    target_link_libraries(bolt_vulkan_transport PUBLIC bolt_vulkan_scene bolt_vulkan_core
                          bolt_backend_assembly_fp32 bolt_backend_solve_fp32)
    add_dependencies(bolt_vulkan_transport bolt_vk_transport_shader)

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
    add_dependencies(vk_arch_profile bolt_vk_transport_shader bolt_vk_pathtrace_shader)

    # Shader pack for vk_arch_profile: mirrors the default validated shaders and substitutes -O SPIR-V
    # for the Flight readout shaders (cuts cold NVIDIA driver pipeline compile from ~92 s to ~16 s).
    set(BOLT_P3_FLIGHT_OPT_DIR "${CMAKE_BINARY_DIR}/shaders_p3_w4_opt")
    set(BOLT_P3_SHADER_DIR "${CMAKE_BINARY_DIR}/shaders_p3_w4")
    set(BOLT_P3_FLIGHT_OPT_SPVS "")
    foreach(fs flight_diffuse flight_prepare_indirect flight_wavefront flight_read)
        set(fspv "${BOLT_P3_FLIGHT_OPT_DIR}/${fs}.comp.spv")
        add_custom_command(
            OUTPUT "${fspv}"
            COMMAND "${BOLT_GLSLC}" --target-env=vulkan1.3 -O -I "${BOLT_VK_SHADER_SRC_DIR}"
                    "${BOLT_ROOT}/shaders/vulkan/${fs}.comp" -o "${fspv}"
            COMMAND "${BOLT_SPIRV_VAL}" --target-env vulkan1.3 "${fspv}"
            DEPENDS "${BOLT_ROOT}/shaders/vulkan/${fs}.comp" ${BOLT_VK_GLSL_HEADERS}
            COMMENT "Compiling & validating -O Flight SPIR-V for ${fs}.comp"
            VERBATIM
        )
        list(APPEND BOLT_P3_FLIGHT_OPT_SPVS "${fspv}")
    endforeach()

    set(BOLT_P3_SHADER_STAMP "${BOLT_P3_SHADER_DIR}/.pack_stamp")
    add_custom_command(
        OUTPUT "${BOLT_P3_SHADER_STAMP}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${BOLT_P3_SHADER_DIR}"
        COMMAND "${CMAKE_COMMAND}" -E copy_directory "${BOLT_VK_SHADER_OUT_DIR}" "${BOLT_P3_SHADER_DIR}"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${BOLT_P3_FLIGHT_OPT_SPVS} "${BOLT_P3_SHADER_DIR}"
        COMMAND "${CMAKE_COMMAND}" -E touch "${BOLT_P3_SHADER_STAMP}"
        DEPENDS bolt_vk_shaders bolt_vk_pathtrace_shader ${BOLT_P3_FLIGHT_OPT_SPVS}
        COMMENT "Packing validated shader directory for vk_arch_profile"
        VERBATIM
    )
    add_custom_target(bolt_vk_p3w4_shader_pack DEPENDS "${BOLT_P3_SHADER_STAMP}")
    add_dependencies(vk_arch_profile bolt_vk_p3w4_shader_pack)
    target_compile_definitions(vk_arch_profile PRIVATE BOLT_P3_SHADER_DIR="${BOLT_P3_SHADER_DIR}")
endif()
