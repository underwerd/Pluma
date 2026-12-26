add_library(bolt_vulkan_restir STATIC "${BOLT_ROOT}/src/vulkan/hybrid_restir_di.cpp")
bolt_vk_configure(bolt_vulkan_restir)
target_link_libraries(bolt_vulkan_restir PUBLIC bolt_vulkan_scene bolt_vulkan_raster)
