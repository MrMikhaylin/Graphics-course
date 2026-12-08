#pragma once

#include <cstdint>

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

namespace landscape
{

constexpr std::uint32_t HEIGHT_MAP_SIZE = 1024;
constexpr std::uint32_t GRID_CELLS = 256;

struct NoiseSettings
{
  int seed{42};
  int octaves{6};
  float frequency{3.5f};
  float lacunarity{2.0f};
  float persistence{0.5f};
  float islandRadius{0.9f};
  float falloff{0.35f};
};

struct Settings
{
  NoiseSettings noise;
  float worldSize{320.0f};
  float heightScale{75.0f};
  float seaLevel{0.16f};
  float materialTiling{72.0f};
  float detailStrength{0.55f};
  float grassDensity{1.0f};
  float grassRadius{40.0f};
  float bladeHeight{0.35f};
  float sandHeight{0.17f};
  float grassHeight{0.58f};
  float snowHeight{0.76f};
  float blendWidth{0.12f};
  float sunAzimuth{215.0f};
  float sunElevation{12.0f};
  float lightIntensity{0.2f};
  float ambient{0.13f};
  float exposure{0.35f};
  bool packedGbuffer{true};
  float decalOpacity{0.75f};
  float decalIntensity{0.65f};
  glm::vec3 lightColor{0.65f, 0.76f, 0.82f};
  glm::vec3 fogColor{0.016f, 0.022f, 0.024f};
  float fogDensity{9.0f};
  float fogHeight{8.5f};
  float fogPatchiness{0.9f};
};

struct alignas(16) ShaderParams
{
  glm::mat4 viewProjection;
  glm::mat4 lightViewProjection;
  glm::vec4 cameraWorldSize;
  glm::vec4 terrainParams;
  glm::vec4 materialHeights;
  glm::vec4 sunDirectionIntensity;
  glm::vec4 sunColorAmbient;
  glm::vec4 fogColorDensity;
  glm::vec4 fogSettings;
  glm::mat4 inverseViewProjection;
  glm::vec4 renderParams;
  glm::vec4 deferredParams;
  glm::vec4 shadowParams;
  glm::vec4 grassParams;   // grassDensity, grassRadius, bladeHeight, 0
};

static_assert(sizeof(ShaderParams) == 368);

} // namespace landscape