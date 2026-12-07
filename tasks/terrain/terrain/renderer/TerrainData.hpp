#pragma once

#include "Terrain.hpp"

#include <cstdint>
#include <vector>

#include <glm/vec2.hpp>

namespace landscape
{

struct Grid
{
  std::vector<glm::vec2> vertices;
  std::vector<std::uint32_t> indices;
};

std::vector<float> generate_height_map(const NoiseSettings& settings);
Grid generate_grid();

} // namespace landscape
