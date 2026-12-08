#include "ShadowMap.hpp"

#include <cmath>
#include <filesystem>

#include <etna/GlobalContext.hpp>
#include <etna/PipelineManager.hpp>
#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>

namespace landscape
{
namespace
{
constexpr std::uint32_t SHADOW_SIZE = 4096;
constexpr std::uint32_t MOMENTS_SIZE = SHADOW_SIZE / 4;
constexpr vk::Format MOMENTS_FORMAT = vk::Format::eR32G32Sfloat;
constexpr const char MOMENTS_PROGRAM[] = "shadow_moments";
} // namespace

glm::mat4 sun_view_projection(glm::vec3 direction, float world_size, float height_scale)
{
  const glm::vec3 center{0.0f, height_scale * 0.5f, 0.0f};
  const glm::vec3 up =
    std::abs(direction.y) > 0.99f ? glm::vec3{0.0f, 0.0f, 1.0f} : glm::vec3{0.0f, 1.0f, 0.0f};
  const auto view = glm::lookAtRH(center, center - direction, up);
  // Project the terrain box, with room for rocks, onto the three light-space axes.
  const glm::vec3 halfExtent = glm::vec3{world_size, height_scale, world_size} * 0.5f + 3.0f;
  const auto radius = glm::abs(glm::vec3{view[0]}) * halfExtent.x +
    glm::abs(glm::vec3{view[1]}) * halfExtent.y + glm::abs(glm::vec3{view[2]}) * halfExtent.z;
  return glm::orthoRH_ZO(-radius.x, radius.x, radius.y, -radius.y, radius.z, -radius.z) * view;
}

ShadowMap::ShadowMap()
  : depth{etna::get_context().createImage(etna::Image::CreateInfo{
      .extent = {SHADOW_SIZE, SHADOW_SIZE, 1},
      .name = "sun_shadow_depth",
      .format = DEPTH_FORMAT,
      .imageUsage =
        vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled,
    })}
  , moments{etna::get_context().createImage(etna::Image::CreateInfo{
      .extent = {MOMENTS_SIZE, MOMENTS_SIZE, 1},
      .name = "sun_shadow_moments",
      .format = MOMENTS_FORMAT,
      .imageUsage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
    })}
  , comparisonSampler{etna::Sampler::CreateInfo{
      .addressMode = vk::SamplerAddressMode::eClampToBorder,
      .mipmapMode = vk::SamplerMipmapMode::eNearest,
      .name = "shadow_compare",
      .compareEnable = true,
      .compareOp = vk::CompareOp::eGreaterOrEqual,
    }}
  , nearestSampler{etna::Sampler::CreateInfo{
      .filter = vk::Filter::eNearest,
      .mipmapMode = vk::SamplerMipmapMode::eNearest,
      .name = "shadow_depth_reads",
    }}
  , linearSampler{etna::Sampler::CreateInfo{
      .addressMode = vk::SamplerAddressMode::eClampToBorder,
      .name = "shadow_filtered_moments",
    }}
{
  const std::filesystem::path shaders{DEFERRED_SHADERS_ROOT};
  etna::create_program(
    MOMENTS_PROGRAM, {shaders / "lighting.vert.spv", shaders / "moments.frag.spv"});
  momentsPipeline = etna::get_context().getPipelineManager().createGraphicsPipeline(
    MOMENTS_PROGRAM,
    etna::GraphicsPipeline::CreateInfo{
      .depthConfig = {.depthTestEnable = vk::False, .depthWriteEnable = vk::False},
      .fragmentShaderOutput = {.colorAttachmentFormats = {MOMENTS_FORMAT}},
    });
}

etna::RenderTargetState ShadowMap::beginDepthPass(vk::CommandBuffer command) const
{
  return {
    command,
    {{0, 0}, {SHADOW_SIZE, SHADOW_SIZE}},
    {},
    {.image = depth.get(), .view = depth.getView({}), .clearDepthStencilValue = {0.0f, 0}}};
}

void ShadowMap::filterMoments(vk::CommandBuffer command) const
{
  const auto descriptors = etna::create_descriptor_set(
    etna::get_shader_program(MOMENTS_PROGRAM).getDescriptorLayoutId(0),
    command,
    {etna::Binding{
      0, depth.genBinding(nearestSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)}});
  const etna::RenderTargetState targets{
    command,
    {{0, 0}, {MOMENTS_SIZE, MOMENTS_SIZE}},
    {{.image = moments.get(),
      .view = moments.getView({}),
      .loadOp = vk::AttachmentLoadOp::eDontCare}},
    {}};
  command.bindPipeline(vk::PipelineBindPoint::eGraphics, momentsPipeline.getVkPipeline());
  command.bindDescriptorSets(
    vk::PipelineBindPoint::eGraphics,
    momentsPipeline.getVkPipelineLayout(),
    0,
    {descriptors.getVkSet()},
    {});
  command.draw(3, 1, 0, 0);
}

etna::ImageBinding ShadowMap::depthBinding() const
{
  return depth.genBinding(comparisonSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal);
}

etna::ImageBinding ShadowMap::momentsBinding() const
{
  return moments.genBinding(linearSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal);
}

} // namespace landscape
