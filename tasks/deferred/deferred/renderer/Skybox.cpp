#include "Skybox.hpp"

#include <cstdint>
#include <filesystem>

#include <etna/Etna.hpp>
#include <etna/GlobalContext.hpp>
#include <etna/PipelineManager.hpp>
#include <glm/trigonometric.hpp>
#include <glm/vec4.hpp>

namespace landscape
{
namespace
{

constexpr std::uint32_t SKY_SIZE = 2048;
constexpr std::uint32_t CLOUD_SIZE = 256;
constexpr std::uint32_t WORKGROUP_SIZE = 8;
constexpr std::uint32_t FACE_COUNT = 6;
constexpr const char SKY_BAKE[] = "sky_bake";
constexpr const char CLOUD_BAKE[] = "cloud_bake";

struct BakeParams
{
  glm::vec4 sunDirectionIntensity;
  glm::vec4 sunColor;
  glm::vec4 cloudLayer;
  glm::vec4 cloudShape;
  glm::ivec4 steps;
};

static_assert(sizeof(BakeParams) == 80);

etna::Image create_cubemap(std::uint32_t size, const char* name)
{
  return etna::get_context().createImage(etna::Image::CreateInfo{
    .extent = {size, size, 1},
    .name = name,
    .format = vk::Format::eR16G16B16A16Sfloat,
    .imageUsage = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
    .layers = FACE_COUNT,
    .flags = vk::ImageCreateFlagBits::eCubeCompatible,
  });
}

void dispatch_bake(
  vk::CommandBuffer command,
  const etna::ComputePipeline& pipeline,
  vk::DescriptorSet descriptors,
  const BakeParams& params,
  std::uint32_t size)
{
  command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.getVkPipeline());
  command.bindDescriptorSets(
    vk::PipelineBindPoint::eCompute, pipeline.getVkPipelineLayout(), 0, {descriptors}, {});
  command.pushConstants(
    pipeline.getVkPipelineLayout(), vk::ShaderStageFlagBits::eCompute, 0, sizeof(params), &params);
  etna::flush_barriers(command);
  command.dispatch(size / WORKGROUP_SIZE, size / WORKGROUP_SIZE, FACE_COUNT);
}

} // namespace

glm::vec3 SkySettings::sunDirection() const
{
  const float azimuth = glm::radians(sunAzimuth);
  const float elevation = glm::radians(sunElevation);
  return {
    glm::cos(elevation) * glm::cos(azimuth),
    glm::sin(elevation),
    glm::cos(elevation) * glm::sin(azimuth),
  };
}

Skybox::Skybox()
  : sky{create_cubemap(SKY_SIZE, "sky_cubemap")}
  , clouds{create_cubemap(CLOUD_SIZE, "cloud_cubemap")}
  , sampler{etna::Sampler::CreateInfo{.name = "sky_sampler"}}
{
  const std::filesystem::path shaderDirectory{DEFERRED_SHADERS_ROOT};
  etna::create_program(CLOUD_BAKE, {shaderDirectory / "cloud_bake.comp.spv"});
  etna::create_program(SKY_BAKE, {shaderDirectory / "sky_bake.comp.spv"});
  auto& manager = etna::get_context().getPipelineManager();
  cloudPipeline = manager.createComputePipeline(CLOUD_BAKE, {});
  skyPipeline = manager.createComputePipeline(SKY_BAKE, {});
}

void Skybox::bake(vk::CommandBuffer command, const SkySettings& settings)
{
  if (bakedSettings == settings)
  {
    return;
  }

  const BakeParams params{
    .sunDirectionIntensity = {settings.sunDirection(), settings.sunIntensity},
    .sunColor = {settings.sunColor, 0.0f},
    .cloudLayer = {settings.cloudBottom, settings.cloudTop, settings.scale, settings.density},
    .cloudShape = {settings.coverage, 0.0f, 0.0f, 0.0f},
    .steps = {settings.viewSteps, settings.shadowSteps, 0, 0},
  };
  const etna::Image::ViewParams arrayView{.type = vk::ImageViewType::e2DArray};
  const etna::Image::ViewParams cubeView{.type = vk::ImageViewType::eCube};
  const auto cloudDescriptors = etna::create_descriptor_set(
    etna::get_shader_program(CLOUD_BAKE).getDescriptorLayoutId(0),
    command,
    {etna::Binding{0, clouds.genBinding({}, vk::ImageLayout::eGeneral, arrayView)}});
  dispatch_bake(command, cloudPipeline, cloudDescriptors.getVkSet(), params, CLOUD_SIZE);

  const auto skyDescriptors = etna::create_descriptor_set(
    etna::get_shader_program(SKY_BAKE).getDescriptorLayoutId(0),
    command,
    {
      etna::Binding{0, sky.genBinding({}, vk::ImageLayout::eGeneral, arrayView)},
      etna::Binding{
        1, clouds.genBinding(sampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal, cubeView)},
    });
  dispatch_bake(command, skyPipeline, skyDescriptors.getVkSet(), params, SKY_SIZE);
  bakedSettings = settings;
}

etna::ImageBinding Skybox::binding() const
{
  return sky.genBinding(
    sampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal, {.type = vk::ImageViewType::eCube});
}

} // namespace landscape
