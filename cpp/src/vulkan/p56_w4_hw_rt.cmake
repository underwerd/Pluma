# Keep Flight unchanged. Insert counting hooks only in private build-tree copies.
set(hw_src "${BOLT_VK_SHADER_SRC_DIR}")
set(hw_dir "${CMAKE_CURRENT_BINARY_DIR}/rt_probes")
file(MAKE_DIRECTORY "${hw_dir}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${hw_src}/flight_common.glsl" "${hw_src}/flight_wf_metal.comp"
    "${hw_src}/flight_diffuse.comp" "${hw_src}/flight_wf_sharp.comp")

function(hw_replace var needle replacement)
    string(FIND "${${var}}" "${needle}" pos)
    if(pos EQUAL -1)
        message(FATAL_ERROR "Flight changed. Review the RT probe hook at ${needle}")
    endif()
    string(REPLACE "${needle}" "${replacement}" result "${${var}}")
    set(${var} "${result}" PARENT_SCOPE)
endfunction()

file(READ "${hw_src}/flight_common.glsl" sharp)
file(READ "${hw_src}/flight_wf_sharp.comp" baseline)
file(READ "${hw_src}/flight_wf_metal.comp" metal)
file(READ "${hw_src}/flight_diffuse.comp" diffuse)
set(gate "bolt_max3(throughput) > 0.25")
set(legacy "${sharp}")
hw_replace(legacy "${gate}" "true")
hw_replace(baseline "flight_common.glsl" "legacy.glsl")
file(CONFIGURE OUTPUT "${hw_dir}/legacy.glsl" CONTENT "${legacy}" @ONLY)
file(CONFIGURE OUTPUT "${hw_dir}/s4.comp" CONTENT "${baseline}" @ONLY)

hw_replace(sharp "${gate}" "((pc.flags & 16u) != 0u || ${gate})")
hw_replace(sharp "++bounce) {" "++bounce) { visit(bounce);")
foreach(queue metal diffuse)
    hw_replace(${queue} "#version 460" "")
    hw_replace(${queue} "void main()" "void queue_entry()")
endforeach()
hw_replace(metal "if (qid >= counters[3]) return;" "if (qid >= counters[3]) return; visit(0u);")
hw_replace(metal "uint64_t gev =" "visit(1u); uint64_t gev =")
# Suppress the append when replaying Q1 against a frozen, already complete queue.
hw_replace(metal "if (forward_q2) {" "if (forward_q2) { return;")
hw_replace(diffuse "if (write_now)" "if (write_now) visit(0u); if (write_now)")
set(no_counts "#ifdef DEVICE_CLOCK\n#define visit(d)\n#endif\n")
file(CONFIGURE OUTPUT "${hw_dir}/diagnostic_flight.glsl" CONTENT "${no_counts}${sharp}" @ONLY)
file(CONFIGURE OUTPUT "${hw_dir}/queue_entry.glsl"
     CONTENT "${no_counts}#ifdef METAL\n${metal}\n#else\n${diffuse}\n#endif\n" @ONLY)

function(hw_shader name source)
    set(out "${BOLT_VK_SHADER_OUT_DIR}/${name}.spv")
    add_custom_command(OUTPUT "${out}"
        COMMAND "${BOLT_GLSLC}" --target-env=vulkan1.3 -O -I "${hw_dir}" -I "${hw_src}" ${ARGN} "${source}" -o "${out}"
        COMMAND "${BOLT_SPIRV_VAL}" --target-env vulkan1.3 "${out}"
        DEPENDS "${source}" ${BOLT_VK_GLSL_HEADERS} "${hw_dir}/legacy.glsl"
                "${hw_dir}/diagnostic_flight.glsl" "${hw_dir}/queue_entry.glsl"
        VERBATIM)
    set(hw_spv ${hw_spv} "${out}" PARENT_SCOPE)
endfunction()

set(hw_spv "")
hw_shader(hw_s4 "${hw_dir}/s4.comp")
hw_shader(hw_spill "${hw_src}/bench_q2_midbounce.comp" -DREPLAY)
foreach(q SHARP METAL DIFFUSE)
    hw_shader(hw_${q} "${hw_src}/bench_rt_diag.comp" -DPROFILE -D${q})
    hw_shader(clock_${q} "${hw_src}/bench_rt_diag.comp" -DPROFILE -D${q} -DDEVICE_CLOCK)
endforeach()
add_custom_target(bolt_vk_rt_probes DEPENDS ${hw_spv})

add_executable(vk_hw_bottleneck_rt "${BOLT_ROOT}/apps/vulkan/vk_hw_bottleneck_rt.cpp")
bolt_vk_configure(vk_hw_bottleneck_rt)
target_link_libraries(vk_hw_bottleneck_rt PRIVATE bolt_vulkan_read bolt_vulkan_transport
    bolt_backend_pencil_fp32 bolt_backend_lamp_fp32 bolt_frontend_formula_fp32
    bolt_frontend_triangles_fp32 bolt_frontend_empty_fp32 bolt_frontend_handmade_fp32 bolt_io_fp32)
add_dependencies(vk_hw_bottleneck_rt bolt_vk_rt_probes)
