#pragma once

#include <etna/GraphicsPipeline.hpp>
#include <etna/RenderTargetStates.hpp>
#include <etna/Sampler.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>

namespace landscape
{

enum class ShadowFilter
{
  Off,
  Hard,
  Pcf,
  Variance
};

glm::mat4 sun_view_projection(glm::vec3 direction, float world_size, float height_scale);

class ShadowMap
{
public:
  ShadowMap();

  [[nodiscard]] etna::RenderTargetState beginDepthPass(vk::CommandBuffer command) const;
  void filterMoments(vk::CommandBuffer command) const;
  etna::ImageBinding depthBinding() const;
  etna::ImageBinding momentsBinding() const;
  vk::Image depthImage() const { return depth.get(); }
  vk::Image momentsImage() const { return moments.get(); }

  static constexpr vk::Format DEPTH_FORMAT = vk::Format::eD32Sfloat;

private:
  etna::Image depth;
  etna::Image moments;
  etna::Sampler comparisonSampler;
  etna::Sampler nearestSampler;
  etna::Sampler linearSampler;
  etna::GraphicsPipeline momentsPipeline;
};

} // namespace landscape