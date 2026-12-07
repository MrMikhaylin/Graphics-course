set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

target_compile_definitions(wsi PUBLIC GLFW_INCLUDE_NONE)

add_executable(terrain
  renderer/main.cpp
  renderer/App.cpp
  renderer/Renderer.cpp
  renderer/TerrainData.cpp
)

target_link_libraries(terrain PRIVATE glfw etna glm::glm wsi gui tinygltf)

target_add_shaders(terrain
  renderer/shaders/terrain.vert
  renderer/shaders/terrain.frag
  renderer/shaders/sky.vert
  renderer/shaders/sky.frag
  renderer/shaders/grass.vert
  renderer/shaders/grass.frag
  renderer/shaders/water.vert
  renderer/shaders/water.frag
)

target_compile_definitions(terrain PRIVATE
  TERRAIN_ASSETS_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/textures"
)