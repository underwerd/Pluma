if(TARGET bolt_vulkan_read AND TARGET bolt_vulkan_transport)
    find_package(ZLIB REQUIRED)
    add_library(bolt_vulkan_snapshot STATIC "${BOLT_ROOT}/src/vulkan/snapshot_gpu.cpp")
    bolt_vk_configure(bolt_vulkan_snapshot)
    target_link_libraries(bolt_vulkan_snapshot PUBLIC bolt_vulkan_read bolt_vulkan_transport PRIVATE ZLIB::ZLIB)

    if(EXISTS "${BOLT_ROOT}/apps/vulkan/vk_snapshot_replay.cpp")
        add_executable(vk_snapshot_replay "${BOLT_ROOT}/apps/vulkan/vk_snapshot_replay.cpp")
        bolt_vk_configure(vk_snapshot_replay)
        target_link_libraries(vk_snapshot_replay PRIVATE bolt_vulkan_snapshot bolt_backend_pencil_fp32
                              bolt_frontend_formula_fp32 bolt_frontend_triangles_fp32 bolt_frontend_empty_fp32
                              bolt_frontend_handmade_fp32 bolt_io_fp32)
    endif()
endif()
