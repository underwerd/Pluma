# Vulkan 1.3 GPU baseline module (BOLT_WITH_VULKAN, built on fp32 libraries).
# Shaders are GLSL 460 compiled with glslc (--target-env=vulkan1.3) and validated by spirv-val.
find_package(Vulkan REQUIRED)
find_program(BOLT_GLSLC NAMES glslc HINTS "$ENV{VULKAN_SDK}/bin" REQUIRED)
find_program(BOLT_SPIRV_VAL NAMES spirv-val HINTS "$ENV{VULKAN_SDK}/bin" REQUIRED)

set(BOLT_VK_SHADER_SRC_DIR "${BOLT_ROOT}/shaders/vulkan")
set(BOLT_VK_SHADER_OUT_DIR "${CMAKE_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${BOLT_VK_SHADER_OUT_DIR}")

file(GLOB BOLT_VK_GLSL_HEADERS CONFIGURE_DEPENDS "${BOLT_VK_SHADER_SRC_DIR}/*.glsl")
file(GLOB BOLT_VK_SHADER_SRCS CONFIGURE_DEPENDS
     "${BOLT_VK_SHADER_SRC_DIR}/*.comp"
     "${BOLT_VK_SHADER_SRC_DIR}/*.vert"
     "${BOLT_VK_SHADER_SRC_DIR}/*.frag")

set(BOLT_VK_SPV_OUTPUTS "")
foreach(sh ${BOLT_VK_SHADER_SRCS})
    get_filename_component(sh_name "${sh}" NAME)
    set(spv "${BOLT_VK_SHADER_OUT_DIR}/${sh_name}.spv")
    add_custom_command(
        OUTPUT "${spv}"
        COMMAND "${BOLT_GLSLC}" --target-env=vulkan1.3 -O -I "${BOLT_VK_SHADER_SRC_DIR}" "${sh}" -o "${spv}"
        COMMAND "${BOLT_SPIRV_VAL}" --target-env vulkan1.3 "${spv}"
        DEPENDS "${sh}" ${BOLT_VK_GLSL_HEADERS}
        COMMENT "Compiling & validating GLSL shader ${sh_name}"
        VERBATIM
    )
    list(APPEND BOLT_VK_SPV_OUTPUTS "${spv}")
endforeach()

add_custom_target(bolt_vk_shaders ALL DEPENDS ${BOLT_VK_SPV_OUTPUTS})

# Helper to configure a Vulkan library or app target consistently.
function(bolt_vk_configure target)
    target_include_directories(${target} PUBLIC "${BOLT_ROOT}/include" "${Vulkan_INCLUDE_DIRS}")
    target_compile_definitions(${target} PRIVATE
                               BOLT_VK_SHADER_DIR="${BOLT_VK_SHADER_OUT_DIR}"
                               BOLT_OUT_DIR="${BOLT_ROOT}/out")
    target_compile_options(${target} PRIVATE -Wno-missing-field-initializers)
    bolt_precision(${target} fp32)
    add_dependencies(${target} bolt_vk_shaders)
endfunction()

# ---- M0: Core Context -----------------------------------------------------------------------
add_library(bolt_vulkan_core STATIC "${BOLT_ROOT}/src/vulkan/context.cpp")
bolt_vk_configure(bolt_vulkan_core)
target_link_libraries(bolt_vulkan_core PUBLIC Vulkan::Vulkan bolt_core_fp32)

add_executable(vk_probe "${BOLT_ROOT}/apps/vulkan/vk_probe.cpp")
bolt_vk_configure(vk_probe)
target_link_libraries(vk_probe PRIVATE bolt_vulkan_core)

# ---- W1: Scene + Dual-TLAS ------------------------------------------------------------------
if(EXISTS "${BOLT_ROOT}/src/vulkan/scene_gpu.cpp")
    add_library(bolt_vulkan_scene STATIC "${BOLT_ROOT}/src/vulkan/scene_gpu.cpp")
    bolt_vk_configure(bolt_vulkan_scene)
    target_link_libraries(bolt_vulkan_scene PUBLIC bolt_vulkan_core bolt_scene_fp32 bolt_material_fp32
                          bolt_backend_assembly_fp32 bolt_backend_carry_fp32 bolt_frontend_triangles_fp32)
    if(EXISTS "${BOLT_ROOT}/apps/vulkan/vk_scene_check.cpp")
        add_executable(vk_scene_check "${BOLT_ROOT}/apps/vulkan/vk_scene_check.cpp")
        bolt_vk_configure(vk_scene_check)
        target_link_libraries(vk_scene_check PRIVATE bolt_vulkan_scene bolt_frontend_formula_fp32 bolt_io_fp32)
    endif()
endif()

# ---- W2: Per-Cell Operators + GPU Solver ----------------------------------------------------
if(EXISTS "${BOLT_ROOT}/src/vulkan/operators_gpu.cpp" AND EXISTS "${BOLT_ROOT}/src/vulkan/solve_gpu.cpp")
    add_library(bolt_vulkan_solve STATIC
                "${BOLT_ROOT}/src/vulkan/operators_gpu.cpp"
                "${BOLT_ROOT}/src/vulkan/solve_gpu.cpp")
    bolt_vk_configure(bolt_vulkan_solve)
    target_link_libraries(bolt_vulkan_solve PUBLIC bolt_vulkan_core bolt_backend_solve_fp32 bolt_backend_assembly_fp32
                          bolt_unified_fp32)
    if(EXISTS "${BOLT_ROOT}/apps/vulkan/vk_solve_check.cpp")
        add_executable(vk_solve_check "${BOLT_ROOT}/apps/vulkan/vk_solve_check.cpp")
        bolt_vk_configure(vk_solve_check)
        target_link_libraries(vk_solve_check PRIVATE bolt_vulkan_solve bolt_backend_frame_fp32 bolt_backend_lamp_fp32
                              bolt_backend_read_fp32 bolt_frontend_formula_fp32 bolt_frontend_triangles_fp32
                              bolt_frontend_empty_fp32 bolt_frontend_handmade_fp32 bolt_io_fp32 bolt_scene_fp32)
    endif()
endif()

# ---- W3: Classic VkRenderPass Hardware Rasterizers ------------------------------------------
if(EXISTS "${BOLT_ROOT}/src/vulkan/raster_gpu.cpp")
    add_library(bolt_vulkan_raster STATIC "${BOLT_ROOT}/src/vulkan/raster_gpu.cpp")
    bolt_vk_configure(bolt_vulkan_raster)
    target_link_libraries(bolt_vulkan_raster PUBLIC bolt_vulkan_core bolt_scene_fp32)
    if(EXISTS "${BOLT_ROOT}/apps/vulkan/vk_raster_check.cpp")
        add_executable(vk_raster_check "${BOLT_ROOT}/apps/vulkan/vk_raster_check.cpp")
        bolt_vk_configure(vk_raster_check)
        target_link_libraries(vk_raster_check PRIVATE bolt_vulkan_raster bolt_backend_pencil_fp32
                              bolt_backend_frame_fp32 bolt_backend_read_fp32 bolt_frontend_formula_fp32
                              bolt_frontend_triangles_fp32 bolt_frontend_empty_fp32 bolt_frontend_handmade_fp32
                              bolt_io_fp32)
    endif()
endif()

# ---- W4: GLSL Material Laws & RNG Certification ---------------------------------------------
if(EXISTS "${BOLT_ROOT}/apps/vulkan/vk_material_check.cpp")
    add_executable(vk_material_check "${BOLT_ROOT}/apps/vulkan/vk_material_check.cpp")
    bolt_vk_configure(vk_material_check)
    target_link_libraries(vk_material_check PRIVATE bolt_vulkan_core bolt_material_fp32 bolt_scene_fp32)
endif()

# ---- M2 Integration: End-to-End Flight GPU Readout ------------------------------------------
if(EXISTS "${BOLT_ROOT}/src/vulkan/read_gpu.cpp" AND TARGET bolt_vulkan_scene AND TARGET bolt_vulkan_raster
   AND TARGET bolt_vulkan_solve)
    add_library(bolt_vulkan_read STATIC "${BOLT_ROOT}/src/vulkan/read_gpu.cpp")
    bolt_vk_configure(bolt_vulkan_read)
    target_link_libraries(bolt_vulkan_read PUBLIC bolt_vulkan_scene bolt_vulkan_raster bolt_vulkan_solve
                          bolt_backend_read_fp32 bolt_backend_frame_fp32)
    if(EXISTS "${BOLT_ROOT}/apps/vulkan/vk_read_scene.cpp")
        add_executable(vk_read_scene "${BOLT_ROOT}/apps/vulkan/vk_read_scene.cpp")
        bolt_vk_configure(vk_read_scene)
        target_link_libraries(vk_read_scene PRIVATE bolt_vulkan_read bolt_backend_pencil_fp32 bolt_backend_lamp_fp32
                              bolt_frontend_formula_fp32 bolt_frontend_triangles_fp32 bolt_frontend_empty_fp32
                              bolt_frontend_handmade_fp32 bolt_io_fp32)
    endif()
endif()

# ---- P2-W4: Unbiased Path Tracer Reference (NEE + MIS + Russian Roulette) ---------------------
if(EXISTS "${BOLT_ROOT}/src/vulkan/pathtrace_gpu.cpp" AND TARGET bolt_vulkan_scene)
    # Optimized SPIR-V (-O) keeps rayQuery loops inlined and avoids unoptimized local-memory bloat,
    # cutting cold driver compile time from ~20s (-O0) to ~1.6s uncached (~3 ms cached).
    set(BOLT_PT_OPT_SPV "${CMAKE_BINARY_DIR}/shaders/pathtrace_opt.spv")
    add_custom_command(
        OUTPUT "${BOLT_PT_OPT_SPV}"
        COMMAND "${BOLT_GLSLC}" --target-env=vulkan1.3 -O -I "${BOLT_VK_SHADER_SRC_DIR}"
                "${BOLT_ROOT}/shaders/vulkan/pathtrace.comp" -o "${BOLT_PT_OPT_SPV}"
        COMMAND "${BOLT_SPIRV_VAL}" --target-env vulkan1.3 "${BOLT_PT_OPT_SPV}"
        DEPENDS "${BOLT_ROOT}/shaders/vulkan/pathtrace.comp" ${BOLT_VK_GLSL_HEADERS}
        COMMENT "Compiling & validating optimized pathtrace.comp SPIR-V (-O)"
        VERBATIM
    )
    add_custom_target(bolt_vk_pathtrace_shader DEPENDS "${BOLT_PT_OPT_SPV}")

    add_library(bolt_vulkan_pathtrace STATIC "${BOLT_ROOT}/src/vulkan/pathtrace_gpu.cpp")
    bolt_vk_configure(bolt_vulkan_pathtrace)
    target_link_libraries(bolt_vulkan_pathtrace PUBLIC bolt_vulkan_scene bolt_vulkan_core)
    add_dependencies(bolt_vulkan_pathtrace bolt_vk_pathtrace_shader)
    if(EXISTS "${BOLT_ROOT}/apps/vulkan/vk_pathtrace.cpp")
        add_executable(vk_pathtrace "${BOLT_ROOT}/apps/vulkan/vk_pathtrace.cpp")
        bolt_vk_configure(vk_pathtrace)
        target_link_libraries(vk_pathtrace PRIVATE bolt_vulkan_pathtrace bolt_scene_fp32 bolt_io_fp32 bolt_core_fp32)
        add_dependencies(vk_pathtrace bolt_vk_pathtrace_shader)
    endif()
endif()
# ---- P3-W3: Gaze Option 2 GPU Region-TLAS Look + End-to-End render_gaze --------------------------
if(EXISTS "${BOLT_ROOT}/src/vulkan/gaze_gpu.cpp" AND TARGET bolt_vulkan_scene)
    add_library(bolt_vulkan_gaze STATIC "${BOLT_ROOT}/src/vulkan/gaze_gpu.cpp")
    bolt_vk_configure(bolt_vulkan_gaze)
    target_link_libraries(bolt_vulkan_gaze PUBLIC bolt_vulkan_scene bolt_vulkan_core
                          bolt_backend_gaze_fp32 bolt_backend_read_fp32 bolt_backend_interface_fp32
                          bolt_backend_assembly_fp32 bolt_backend_carry_fp32 bolt_geometry_fp32 bolt_unified_fp32)
endif()

if(EXISTS "${BOLT_ROOT}/apps/vulkan/vk_render_gaze.cpp" AND TARGET bolt_vulkan_gaze
   AND TARGET bolt_vulkan_raster AND TARGET bolt_vulkan_read)
    add_executable(vk_render_gaze "${BOLT_ROOT}/apps/vulkan/vk_render_gaze.cpp")
    bolt_vk_configure(vk_render_gaze)
    target_link_libraries(vk_render_gaze PRIVATE bolt_vulkan_gaze bolt_vulkan_read bolt_vulkan_raster
                          bolt_vulkan_solve bolt_vulkan_scene bolt_vulkan_core
                          bolt_backend_fused_fp32 bolt_backend_gaze_fp32 bolt_backend_read_fp32
                          bolt_backend_pencil_fp32 bolt_backend_frame_fp32 bolt_backend_solve_fp32
                          bolt_backend_lamp_fp32 bolt_backend_carry_fp32 bolt_backend_assembly_fp32
                          bolt_backend_interface_fp32 bolt_backend_empty_fp32 bolt_unified_fp32
                          bolt_frontend_triangles_fp32 bolt_frontend_formula_fp32 bolt_frontend_group_fp32
                          bolt_frontend_handmade_fp32 bolt_frontend_empty_fp32
                          bolt_scene_fp32 bolt_material_fp32 bolt_geometry_fp32 bolt_io_fp32 bolt_core_fp32)
endif()

include("${BOLT_ROOT}/src/vulkan/p3_w4_arch.cmake")
include("${BOLT_ROOT}/src/vulkan/p4_w1_opbuild.cmake")
include("${BOLT_ROOT}/src/vulkan/p4_w4_caustics.cmake")
include("${BOLT_ROOT}/src/vulkan/p56_w3_hw_solve.cmake")
include("${BOLT_ROOT}/src/vulkan/p56_w1_snapshot.cmake")
include("${BOLT_ROOT}/src/vulkan/p56_w4_hw_rt.cmake")
include("${BOLT_ROOT}/src/vulkan/p56_w2_opsynth.cmake")
include("${BOLT_ROOT}/src/vulkan/p7_w4_denoiser.cmake")
include("${BOLT_ROOT}/src/vulkan/p7_w2_restir.cmake")
include("${BOLT_ROOT}/src/vulkan/p7_w1_amortized.cmake")
include("${BOLT_ROOT}/src/vulkan/p7_w3_actor.cmake")
include("${BOLT_ROOT}/src/vulkan/p7_hybrid_realtime.cmake")
include("${BOLT_ROOT}/src/vulkan/p8_web_roam.cmake")
add_library(bolt_vulkan_operator_full STATIC
            "${BOLT_ROOT}/src/vulkan/operator_full_gpu.cpp"
            "${BOLT_ROOT}/src/vulkan/operator_full_layout.cpp")
bolt_vk_configure(bolt_vulkan_operator_full)
target_link_libraries(bolt_vulkan_operator_full PUBLIC bolt_vulkan_scene bolt_vulkan_solve
                      bolt_frontend_formula_fp32)

add_executable(vk_operator_full_check "${BOLT_ROOT}/apps/vulkan/vk_operator_full_check.cpp")
bolt_vk_configure(vk_operator_full_check)
if(TARGET vk_read_scene)
    target_link_libraries(vk_read_scene PRIVATE bolt_vulkan_operator_full bolt_vulkan_opsynth)
endif()
target_link_libraries(vk_operator_full_check PRIVATE bolt_vulkan_operator_full bolt_vulkan_opsynth bolt_vulkan_transport
                      bolt_vulkan_read bolt_backend_pencil_fp32 bolt_backend_lamp_fp32
                      bolt_frontend_empty_fp32 bolt_frontend_handmade_fp32 bolt_io_fp32)
include("${BOLT_ROOT}/src/vulkan/p10_w3_adaptive_k.cmake")
include("${BOLT_ROOT}/src/vulkan/p10_w2_gaze_native.cmake")
include("${BOLT_ROOT}/src/vulkan/p12_w1_cold_e2e.cmake")
