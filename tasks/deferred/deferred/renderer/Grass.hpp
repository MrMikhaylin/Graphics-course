#pragma once

#include <etna/BlockingTransferHelper.hpp>
#include <etna/ComputePipeline.hpp>
#include <glm/mat4x4.hpp>

namespace landscape
{

class Grass
{
public:
  Grass(etna::BlockingTransferHelper& transfer, etna::OneShotCmdMgr& commands);

  void generate(
    vk::CommandBuffer command,
    const etna::Buffer& uniforms,
    etna::ImageBinding height_map,
    etna::ImageBinding mask,
    const glm::mat4& view_projection,
    float radius) const;
  etna::BufferBinding instanceBinding() const;
  void draw(vk::CommandBuffer command) const;

  static constexpr float MAX_RADIUS = 40.0f;

private:
  etna::Buffer instances;
  etna::Buffer indirect;
  etna::Buffer indices;
  etna::ComputePipeline generation;
};

} // namespace landscape
