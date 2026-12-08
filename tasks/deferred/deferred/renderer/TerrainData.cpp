#include "TerrainData.hpp"

#include <algorithm>
#include <cmath>

namespace landscape
{
namespace
{

std::uint32_t hash(int x, int y, std::uint32_t seed)
{
  auto value = seed ^ (static_cast<std::uint32_t>(x) * 0x9e3779b9u) ^
    (static_cast<std::uint32_t>(y) * 0x85ebca6bu);
  value ^= value >> 16;
  value *= 0x7feb352du;
  value ^= value >> 15;
  value *= 0x846ca68bu;
  return value ^ (value >> 16);
}

float gradient(std::uint32_t value, float x, float y)
{
  constexpr float DIAGONAL = 0.70710678f;
  switch (value & 7u)
  {
  case 0:
    return x;
  case 1:
    return -x;
  case 2:
    return y;
  case 3:
    return -y;
  case 4:
    return (x + y) * DIAGONAL;
  case 5:
    return (x - y) * DIAGONAL;
  case 6:
    return (-x + y) * DIAGONAL;
  default:
    return (-x - y) * DIAGONAL;
  }
}

float fade(float value)
{
  return value * value * value * (value * (value * 6.0f - 15.0f) + 10.0f);
}

float perlin(float x, float y, std::uint32_t seed)
{
  const int cellX = static_cast<int>(std::floor(x));
  const int cellY = static_cast<int>(std::floor(y));
  const float localX = x - static_cast<float>(cellX);
  const float localY = y - static_cast<float>(cellY);
  const float weightX = fade(localX);
  const float weightY = fade(localY);
  const float bottom = std::lerp(
    gradient(hash(cellX, cellY, seed), localX, localY),
    gradient(hash(cellX + 1, cellY, seed), localX - 1.0f, localY),
    weightX);
  const float top = std::lerp(
    gradient(hash(cellX, cellY + 1, seed), localX, localY - 1.0f),
    gradient(hash(cellX + 1, cellY + 1, seed), localX - 1.0f, localY - 1.0f),
    weightX);
  return std::lerp(bottom, top, weightY);
}

} // namespace

std::vector<float> generate_height_map(const NoiseSettings& settings)
{
  const int octaves = std::clamp(settings.octaves, 1, 12);
  const float baseFrequency = std::clamp(settings.frequency, 0.25f, 32.0f);
  const float lacunarity = std::clamp(settings.lacunarity, 1.0f, 4.0f);
  const float persistence = std::clamp(settings.persistence, 0.0f, 1.0f);
  const float radius = std::clamp(settings.islandRadius, 0.05f, 1.0f);
  const float falloff = std::clamp(settings.falloff, 0.01f, radius);
  const auto seed = static_cast<std::uint32_t>(settings.seed);
  std::vector<float> heights(static_cast<std::size_t>(HEIGHT_MAP_SIZE) * HEIGHT_MAP_SIZE);
  float maximum = 0.0f;

  for (std::uint32_t y = 0; y < HEIGHT_MAP_SIZE; ++y)
  {
    const float v = static_cast<float>(y) / static_cast<float>(HEIGHT_MAP_SIZE - 1);
    const float localZ = v * 2.0f - 1.0f;
    const float valleyCenter =
      0.1f * std::sin(localZ * 3.7f) + 0.025f * std::sin(localZ * 9.0f) + 0.015f;
    const float valleyWidth = 0.34f + 0.045f * std::cos(localZ * 4.5f + 0.8f);
    const float valleyEnd = std::clamp((localZ + 0.55f) / 0.3f, 0.0f, 1.0f);
    const float valleyLength = valleyEnd * valleyEnd * (3.0f - 2.0f * valleyEnd);
    for (std::uint32_t x = 0; x < HEIGHT_MAP_SIZE; ++x)
    {
      const float u = static_cast<float>(x) / static_cast<float>(HEIGHT_MAP_SIZE - 1);
      const float distance = std::hypot(u * 2.0f - 1.0f, v * 2.0f - 1.0f);
      const float coast = std::clamp((radius - distance) / falloff, 0.0f, 1.0f);
      const float mask = coast * coast * (3.0f - 2.0f * coast);
      float frequency = baseFrequency;
      float amplitude = 1.0f;
      float noise = 0.0f;
      float amplitudeSum = 0.0f;

      for (int octave = 0; octave < octaves; ++octave)
      {
        noise += perlin(u * frequency + 17.13f, v * frequency + 29.71f, seed) * amplitude;
        amplitudeSum += amplitude;
        frequency *= lacunarity;
        amplitude *= persistence;
      }

      const float hills = std::clamp(0.5f + noise / amplitudeSum, 0.0f, 1.0f);
      const float valleyDistance = std::abs(u * 2.0f - 1.0f - valleyCenter);
      const float valleyEdge = std::clamp((valleyDistance - 0.045f) / valleyWidth, 0.0f, 1.0f);
      const float valley =
        (1.0f - valleyEdge * valleyEdge * (3.0f - 2.0f * valleyEdge)) * valleyLength;
      const float bank = std::clamp(valleyDistance / 0.18f, 0.0f, 1.0f);
      const float valleyFloor =
        std::clamp(0.095f + 0.1f * noise / amplitudeSum + 0.035f * bank * bank, 0.0f, 1.0f);
      const float height = std::lerp(hills, valleyFloor, valley) * mask;
      heights[static_cast<std::size_t>(y) * HEIGHT_MAP_SIZE + x] = height;
      maximum = std::max(maximum, height);
    }
  }

  if (maximum > 0.0f)
  {
    for (float& height : heights)
    {
      height *= 0.85f / maximum;
    }
  }
  return heights;
}

Grid generate_grid()
{
  constexpr std::uint32_t SIDE = GRID_CELLS + 1;
  Grid grid;
  grid.vertices.reserve(static_cast<std::size_t>(SIDE) * SIDE);
  grid.indices.reserve(static_cast<std::size_t>(GRID_CELLS) * GRID_CELLS * 6);

  for (std::uint32_t y = 0; y < SIDE; ++y)
  {
    for (std::uint32_t x = 0; x < SIDE; ++x)
    {
      grid.vertices.emplace_back(
        static_cast<float>(x) / static_cast<float>(GRID_CELLS),
        static_cast<float>(y) / static_cast<float>(GRID_CELLS));
    }
  }

  for (std::uint32_t y = 0; y < GRID_CELLS; ++y)
  {
    for (std::uint32_t x = 0; x < GRID_CELLS; ++x)
    {
      const auto topLeft = y * SIDE + x;
      grid.indices.insert(
        grid.indices.end(),
        {topLeft, topLeft + SIDE, topLeft + 1, topLeft + 1, topLeft + SIDE, topLeft + SIDE + 1});
    }
  }
  return grid;
}

} // namespace landscape
