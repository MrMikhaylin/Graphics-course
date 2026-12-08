#include "PostProcess.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include <etna/Etna.hpp>
#include <etna/GlobalContext.hpp>
#include <etna/PipelineManager.hpp>
#include <etna/RenderTargetStates.hpp>
#include <stb_image.h>

namespace landscape
{
namespace
{

constexpr int LUT_SIZE = 32;
constexpr int LUT_CELLS = LUT_SIZE * LUT_SIZE * LUT_SIZE;
constexpr std::uint32_t BIN_COUNT = 100;
constexpr std::uint32_t GROUP_WIDTH = 16;
constexpr std::uint32_t GROUP_HEIGHT = 8;
constexpr const char RANGE_PROGRAM[] = "luminance_range";
constexpr const char HISTOGRAM_PROGRAM[] = "luminance_histogram";
constexpr const char EXPOSURE_PROGRAM[] = "auto_exposure";
constexpr const char DISPLAY_PROGRAM[] = "display_hdr";

struct Statistics
{
  std::uint32_t minimum;
  std::uint32_t maximum;
  std::array<std::uint32_t, BIN_COUNT> histogram;
  float exposure;
};

static_assert(offsetof(Statistics, exposure) == (2 + BIN_COUNT) * sizeof(std::uint32_t));

struct AnalysisParams
{
  std::uint32_t sharedMemory;
  float deltaTime;
};

struct DisplayParams
{
  std::uint32_t toneMapping;
  std::uint32_t colorGrade;
  std::uint32_t outputIsSrgb;
  float exposureBias;
};

static_assert(sizeof(AnalysisParams) == 8 && sizeof(DisplayParams) == 16);

struct ColorCell
{
  std::array<std::uint64_t, 3> sum{};
  std::uint64_t count{0};
};

using Pixel = std::array<std::uint8_t, 4>;
using ImagePixels = std::unique_ptr<stbi_uc, decltype(&stbi_image_free)>;

ImagePixels load_reference(const std::filesystem::path& path, int& width, int& height)
{
  ImagePixels image{stbi_load(path.string().c_str(), &width, &height, nullptr, 4), stbi_image_free};
  if (!image)
  {
    throw std::runtime_error{"Cannot load LUT reference " + path.string()};
  }
  return image;
}

std::array<int, 3> cell_coordinates(int index)
{
  return {index % LUT_SIZE, index / LUT_SIZE % LUT_SIZE, index / (LUT_SIZE * LUT_SIZE)};
}

std::vector<Pixel> build_lut()
{
  const std::filesystem::path assets{TONEMAPPING_ASSETS_ROOT};
  int width = 0;
  int height = 0;
  int gradedWidth = 0;
  int gradedHeight = 0;
  const auto source = load_reference(assets / "source.png", width, height);
  const auto graded = load_reference(assets / "graded.png", gradedWidth, gradedHeight);
  if (width != gradedWidth || height != gradedHeight)
  {
    throw std::runtime_error{"LUT reference images must have the same size"};
  }

  std::vector<ColorCell> cells(LUT_CELLS);
  const auto pixelCount = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  for (std::size_t index = 0; index < pixelCount * 4; index += 4)
  {
    const int r = source.get()[index] * LUT_SIZE / 256;
    const int g = source.get()[index + 1] * LUT_SIZE / 256;
    const int b = source.get()[index + 2] * LUT_SIZE / 256;
    auto& cell = cells[r + LUT_SIZE * (g + LUT_SIZE * b)];
    for (std::size_t channel = 0; channel < cell.sum.size(); ++channel)
    {
      cell.sum[channel] += graded.get()[index + channel];
    }
    ++cell.count;
  }

  std::vector<Pixel> lut(LUT_CELLS);
  std::vector<int> filled;
  for (int index = 0; index < LUT_CELLS; ++index)
  {
    const auto& cell = cells[index];
    if (cell.count == 0)
    {
      continue;
    }
    for (std::size_t channel = 0; channel < cell.sum.size(); ++channel)
    {
      lut[index][channel] =
        static_cast<std::uint8_t>((cell.sum[channel] + cell.count / 2) / cell.count);
    }
    lut[index][3] = 255;
    filled.push_back(index);
  }

  for (int index = 0; index < LUT_CELLS; ++index)
  {
    if (cells[index].count > 0)
    {
      continue;
    }
    const auto [r, g, b] = cell_coordinates(index);
    int nearest = filled.front();
    int nearestDistance = std::numeric_limits<int>::max();
    for (const int sample : filled)
    {
      const auto [sr, sg, sb] = cell_coordinates(sample);
      const int dr = r - sr;
      const int dg = g - sg;
      const int db = b - sb;
      const int distance = dr * dr + dg * dg + db * db;
      if (distance < nearestDistance)
      {
        nearest = sample;
        nearestDistance = distance;
      }
    }
    lut[index] = lut[nearest];
  }

  std::cout << "[LUT] filled " << filled.size() << " / " << LUT_CELLS << " cells\n";
  std::cout << "[LUT] cell[0] = "
            << int(lut[0][0]) << "," << int(lut[0][1]) << "," << int(lut[0][2]) << "\n";
  std::cout << "[LUT] cell[mid] = "
            << int(lut[LUT_CELLS / 2][0]) << "," << int(lut[LUT_CELLS / 2][1])
            << "," << int(lut[LUT_CELLS / 2][2]) << "\n";
  return lut;
}

void dispatch_analysis(
  vk::CommandBuffer command,
  const etna::ComputePipeline& pipeline,
  vk::DescriptorSet descriptors,
  const AnalysisParams& params,
  std::uint32_t groups_x,
  std::uint32_t groups_y)
{
  command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.getVkPipeline());
  command.bindDescriptorSets(
    vk::PipelineBindPoint::eCompute, pipeline.getVkPipelineLayout(), 0, {descriptors}, {});
  command.pushConstants(
    pipeline.getVkPipelineLayout(), vk::ShaderStageFlagBits::eCompute, 0, sizeof(params), &params);
  etna::flush_barriers(command);
  command.dispatch(groups_x, groups_y, 1);
}

void sync_analysis(vk::CommandBuffer command, vk::Buffer buffer)
{
  etna::set_state(
    command,
    buffer,
    vk::PipelineStageFlagBits2::eComputeShader,
    vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
    ForceSetState::eTrue);
}

} // namespace

PostProcess::PostProcess(
  etna::BlockingTransferHelper& transfer_helper, etna::OneShotCmdMgr& commands)
  : lut{etna::get_context().createImage(etna::Image::CreateInfo{
      .extent = {LUT_SIZE, LUT_SIZE, LUT_SIZE},
      .name = "color_lut",
      .format = vk::Format::eR8G8B8A8Unorm,
      .imageUsage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
      .type = vk::ImageType::e3D,
    })}
  , stats{etna::get_context().createBuffer(etna::Buffer::CreateInfo{
      .size = sizeof(Statistics),
      .bufferUsage =
        vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst,
      .name = "luminance_statistics",
    })}
  , hdrSampler{etna::Sampler::CreateInfo{.filter = vk::Filter::eNearest, .name = "hdr_sampler"}}
  , lutSampler{etna::Sampler::CreateInfo{
      .addressMode = vk::SamplerAddressMode::eClampToEdge,
      .name = "color_lut_sampler",
      .maxLod = 0.0f,
    }}
{
  const auto pixels = build_lut();
  std::cout << "[LUT] uploading " << pixels.size() << " pixels (manual copyBufferToImage)\n";

  // Ручная загрузка LUT через copyBufferToImage
  auto staging = etna::get_context().createBuffer(etna::Buffer::CreateInfo{
    .size = pixels.size() * sizeof(Pixel),
    .bufferUsage = vk::BufferUsageFlagBits::eTransferSrc,
    .name = "lut_staging",
  });
transfer_helper.uploadBuffer<Pixel>(commands, staging, 0, pixels);

  {
    auto command = commands.start();
    ETNA_CHECK_VK_RESULT(command.begin(vk::CommandBufferBeginInfo{}));

    // Переводим lut в eTransferDstOptimal
    const vk::ImageMemoryBarrier2 toTransfer{
      .srcStageMask = vk::PipelineStageFlagBits2::eTopOfPipe,
      .srcAccessMask = {},
      .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
      .dstAccessMask = vk::AccessFlagBits2::eTransferWrite,
      .oldLayout = vk::ImageLayout::eUndefined,
      .newLayout = vk::ImageLayout::eTransferDstOptimal,
      .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
      .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
      .image = lut.get(),
      .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, vk::RemainingMipLevels, 0, vk::RemainingArrayLayers},
    };
    command.pipelineBarrier2(
      vk::DependencyInfo{.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &toTransfer});

    // copyBufferToImage с явными bufferRowLength/bufferImageHeight/imageExtent
    const vk::BufferImageCopy region{
      .bufferOffset = 0,
      .bufferRowLength = LUT_SIZE,      // 32
      .bufferImageHeight = LUT_SIZE,    // 32
      .imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
      .imageOffset = {0, 0, 0},
      .imageExtent = {LUT_SIZE, LUT_SIZE, LUT_SIZE},  // 32, 32, 32
    };
    command.copyBufferToImage(
      staging.get(),
      lut.get(),
      vk::ImageLayout::eTransferDstOptimal,
      {region});

    // Переводим lut в eShaderReadOnlyOptimal
    const vk::ImageMemoryBarrier2 toShaderRead{
      .srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
      .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
      .dstStageMask = vk::PipelineStageFlagBits2::eFragmentShader,
      .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
      .oldLayout = vk::ImageLayout::eTransferDstOptimal,
      .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
      .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
      .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
      .image = lut.get(),
      .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, vk::RemainingMipLevels, 0, vk::RemainingArrayLayers},
    };
    command.pipelineBarrier2(
      vk::DependencyInfo{.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &toShaderRead});

    ETNA_CHECK_VK_RESULT(command.end());
    commands.submitAndWait(command);
    std::cout << "[LUT] copyBufferToImage done, layout eShaderReadOnlyOptimal\n";
  }

  const std::filesystem::path shaders{DEFERRED_SHADERS_ROOT};
  etna::create_program(RANGE_PROGRAM, {shaders / "luminance_range.comp.spv"});
  etna::create_program(HISTOGRAM_PROGRAM, {shaders / "luminance_histogram.comp.spv"});
  etna::create_program(EXPOSURE_PROGRAM, {shaders / "auto_exposure.comp.spv"});
  etna::create_program(DISPLAY_PROGRAM, {shaders / "lighting.vert.spv", shaders / "post.frag.spv"});

  auto& manager = etna::get_context().getPipelineManager();
  rangePipeline = manager.createComputePipeline(RANGE_PROGRAM, {});
  histogramPipeline = manager.createComputePipeline(HISTOGRAM_PROGRAM, {});
  exposurePipeline = manager.createComputePipeline(EXPOSURE_PROGRAM, {});
}

void PostProcess::resize(vk::Extent2D extent)
{
  hdr = etna::get_context().createImage(etna::Image::CreateInfo{
    .extent = {extent.width, extent.height, 1},
    .name = "scene_hdr",
    .format = HDR_FORMAT,
    .imageUsage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
  });
}

void PostProcess::setOutputFormat(vk::Format format)
{
  outputIsSrgb = format == vk::Format::eB8G8R8A8Srgb || format == vk::Format::eR8G8B8A8Srgb ||
    format == vk::Format::eA8B8G8R8SrgbPack32 || format == vk::Format::eR8G8B8Srgb ||
    format == vk::Format::eB8G8R8Srgb;
  etna::GraphicsPipeline::CreateInfo info;
  info.depthConfig.depthTestEnable = vk::False;
  info.depthConfig.depthWriteEnable = vk::False;
  info.fragmentShaderOutput.colorAttachmentFormats = {format};
  displayPipeline = {};
  displayPipeline =
    etna::get_context().getPipelineManager().createGraphicsPipeline(DISPLAY_PROGRAM, info);
}

vk::Image PostProcess::hdrImage() const
{
  return hdr.get();
}

vk::ImageView PostProcess::hdrView() const
{
  return hdr.getView({});
}

void PostProcess::analyze(vk::CommandBuffer command, const PostSettings& settings, float delta_time)
{
  if (!initialized)
  {
    etna::set_state(
      command,
      stats.get(),
      vk::PipelineStageFlagBits2::eTransfer,
      vk::AccessFlagBits2::eTransferWrite);
    etna::flush_barriers(command);
    command.fillBuffer(
      stats.get(),
      offsetof(Statistics, exposure),
      sizeof(float),
      std::bit_cast<std::uint32_t>(0.35f));
    initialized = true;
  }

  if (!settings.toneMapping)
  {
    return;
  }

  etna::set_state(
    command,
    stats.get(),
    vk::PipelineStageFlagBits2::eTransfer,
    vk::AccessFlagBits2::eTransferWrite);
  etna::flush_barriers(command);

  command.fillBuffer(
    stats.get(),
    0,
    sizeof(std::uint32_t),
    std::bit_cast<std::uint32_t>(std::numeric_limits<float>::max()));
  command.fillBuffer(
    stats.get(),
    offsetof(Statistics, maximum),
    offsetof(Statistics, exposure) - offsetof(Statistics, maximum),
    0);
  const AnalysisParams params{settings.sharedMemory ? 1u : 0u, std::clamp(delta_time, 0.0f, 0.1f)};
  const auto extent = hdr.getExtent();
  const auto groupsX = (extent.width + GROUP_WIDTH - 1) / GROUP_WIDTH;
  const auto groupsY = (extent.height + GROUP_HEIGHT - 1) / GROUP_HEIGHT;
  const auto image = hdr.genBinding(hdrSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal);

  const auto range = etna::create_descriptor_set(
    etna::get_shader_program(RANGE_PROGRAM).getDescriptorLayoutId(0),
    command,
    {etna::Binding{0, image}, etna::Binding{1, stats.genBinding()}});
  sync_analysis(command, stats.get());
  dispatch_analysis(command, rangePipeline, range.getVkSet(), params, groupsX, groupsY);

  const auto histogram = etna::create_descriptor_set(
    etna::get_shader_program(HISTOGRAM_PROGRAM).getDescriptorLayoutId(0),
    command,
    {etna::Binding{0, image}, etna::Binding{1, stats.genBinding()}});
  sync_analysis(command, stats.get());
  dispatch_analysis(command, histogramPipeline, histogram.getVkSet(), params, groupsX, groupsY);

  const auto exposure = etna::create_descriptor_set(
    etna::get_shader_program(EXPOSURE_PROGRAM).getDescriptorLayoutId(0),
    command,
    {etna::Binding{1, stats.genBinding()}});
  sync_analysis(command, stats.get());
  dispatch_analysis(command, exposurePipeline, exposure.getVkSet(), params, 1, 1);
}

void PostProcess::draw(
  vk::CommandBuffer command,
  vk::Image output,
  vk::ImageView output_view,
  const PostSettings& settings) const
{
  const auto descriptors = etna::create_descriptor_set(
    etna::get_shader_program(DISPLAY_PROGRAM).getDescriptorLayoutId(0),
    command,
    {
      etna::Binding{0, hdr.genBinding(hdrSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
      etna::Binding{1, stats.genBinding()},
      etna::Binding{
        2,
        lut.genBinding(
          lutSampler.get(),
          vk::ImageLayout::eShaderReadOnlyOptimal,
          {.type = vk::ImageViewType::e3D}),
      },
    });
  etna::set_state(
    command,
    stats.get(),
    vk::PipelineStageFlagBits2::eFragmentShader,
    vk::AccessFlagBits2::eShaderStorageRead);

  const auto extent = hdr.getExtent();
  const etna::RenderTargetState targets{
    command,
    {{0, 0}, {extent.width, extent.height}},
    {{.image = output, .view = output_view}},
    {},
  };
  const DisplayParams params{
    settings.toneMapping ? 1u : 0u,
    settings.colorGrade ? 1u : 0u,
    outputIsSrgb ? 1u : 0u,
    settings.exposureBias,
  };
  command.bindPipeline(vk::PipelineBindPoint::eGraphics, displayPipeline.getVkPipeline());
  command.bindDescriptorSets(
    vk::PipelineBindPoint::eGraphics,
    displayPipeline.getVkPipelineLayout(),
    0,
    {descriptors.getVkSet()},
    {});
  command.pushConstants(
    displayPipeline.getVkPipelineLayout(),
    vk::ShaderStageFlagBits::eFragment,
    0,
    sizeof(params),
    &params);
  command.draw(3, 1, 0, 0);
}

} // namespace landscape