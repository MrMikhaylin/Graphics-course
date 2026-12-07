#pragma once

#include <optional>

#include <etna/ComputePipeline.hpp>
#include <etna/Image.hpp>
#include <etna/Sampler.hpp>
#include <glm/vec3.hpp>

namespace landscape
{

struct SkySettings
{
  bool operator==(const SkySettings&) const = default;
  glm::vec3 sunDirection() const;

  float sunAzimuth{241.0f};
  float sunElevation{15.0f};
  float sunIntensity{0.2f};
  glm::vec3 sunColor{0.65f, 0.76f, 0.82f};
  float coverage{0.65f};
  float density{0.085f};
  float scale{0.012f};
  float cloudBottom{65.0f};
  float cloudTop{145.0f};
  int viewSteps{18};
  int shadowSteps{4};
};

class Skybox
{
public:
  Skybox();

  void bake(vk::CommandBuffer command, const SkySettings& settings);
  etna::ImageBinding binding() const;

private:
  etna::Image sky;
  etna::Image clouds;
  etna::Sampler sampler;
  etna::ComputePipeline cloudPipeline;
  etna::ComputePipeline skyPipeline;
  std::optional<SkySettings> bakedSettings;
};

} // namespace landscape
