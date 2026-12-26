if(TARGET bolt_vulkan_read)
    add_library(bolt_vulkan_actor STATIC "${BOLT_ROOT}/src/vulkan/hybrid_dynamic_actor.cpp")
    bolt_vk_configure(bolt_vulkan_actor)
    target_link_libraries(bolt_vulkan_actor PUBLIC bolt_vulkan_read)

    if(EXISTS "${BOLT_ROOT}/apps/vulkan/vk_hybrid_actor_check.cpp")
        add_executable(vk_hybrid_actor_check "${BOLT_ROOT}/apps/vulkan/vk_hybrid_actor_check.cpp")
        bolt_vk_configure(vk_hybrid_actor_check)
        target_link_libraries(vk_hybrid_actor_check PRIVATE bolt_vulkan_actor bolt_backend_pencil_fp32
                              bolt_backend_lamp_fp32 bolt_frontend_formula_fp32 bolt_frontend_triangles_fp32
                              bolt_frontend_empty_fp32 bolt_frontend_handmade_fp32 bolt_io_fp32)
    endif()
endif()
