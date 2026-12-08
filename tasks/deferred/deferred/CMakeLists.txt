set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

target_compile_definitions(wsi PUBLIC GLFW_INCLUDE_NONE)

add_executable(deferred
  renderer/main.cpp
  renderer/App.cpp
  renderer/Renderer.cpp
  renderer/TerrainData.cpp
  renderer/Skybox.cpp
  renderer/PostProcess.cpp
  renderer/ShadowMap.cpp
  renderer/Grass.cpp
)

target_link_libraries(deferred PRIVATE glfw etna glm::glm wsi gui tinygltf)

target_add_shaders(deferred
  renderer/shaders/terrain.vert
  renderer/shaders/terrain.frag
  renderer/shaders/rock.vert
  renderer/shaders/rock.frag
  renderer/shaders/depth.frag
  renderer/shaders/lighting.vert
  renderer/shaders/lighting.frag
  renderer/shaders/decal.vert
  renderer/shaders/decal.frag
  renderer/shaders/sky.vert
  renderer/shaders/sky.frag
  renderer/shaders/grass.vert
  renderer/shaders/grass.frag
  renderer/shaders/water.vert
  renderer/shaders/water.frag
  renderer/shaders/cloud_bake.comp
  renderer/shaders/sky_bake.comp

  renderer/shaders/luminance_range.comp
  renderer/shaders/luminance_histogram.comp
  renderer/shaders/auto_exposure.comp
  renderer/shaders/post.frag

  renderer/shaders/moments.frag
  renderer/shaders/terrain_shadow.vert
  renderer/shaders/rock_shadow.vert

  renderer/shaders/place_grass.comp
)

target_compile_definitions(deferred PRIVATE
  TERRAIN_ASSETS_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/textures"
  TONEMAPPING_ASSETS_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/textures"
)