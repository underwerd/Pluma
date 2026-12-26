# Persistent renderer and snapshot preparation utility for tools/vk_web_roam.
if(TARGET bolt_vulkan_amortized AND TARGET bolt_vulkan_restir AND TARGET bolt_vulkan_actor
   AND TARGET bolt_vulkan_denoiser AND TARGET bolt_vulkan_pathtrace AND TARGET vk_snapshot_replay)
    add_executable(vk_hybrid_roam "${BOLT_ROOT}/apps/vulkan/vk_hybrid_roam.cpp")
    bolt_vk_configure(vk_hybrid_roam)
    target_link_libraries(vk_hybrid_roam PRIVATE
                          bolt_vulkan_amortized
                          bolt_vulkan_restir
                          bolt_vulkan_actor
                          bolt_vulkan_denoiser
                          bolt_vulkan_snapshot
                          bolt_vulkan_pathtrace)
    add_dependencies(vk_hybrid_roam vk_snapshot_replay)
endif()
