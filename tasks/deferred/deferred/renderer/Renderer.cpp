#include "Renderer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include <etna/BlockingTransferHelper.hpp>
#include <etna/Etna.hpp>
#include <etna/GlobalContext.hpp>
#include <etna/PerFrameCmdMgr.hpp>
#include <etna/PipelineManager.hpp>
#include <etna/RenderTargetStates.hpp>
#include <etna/Sampler.hpp>
#include <etna/Window.hpp>
#include <imgui.h>
#include <glm/gtc/matrix_transform.hpp>
#include <stb_image.h>

#include "gui/ImGuiRenderer.hpp"
#include "Terrain.hpp"
#include "TerrainData.hpp"
#include "Skybox.hpp"
#include "PostProcess.hpp"
#include "ShadowMap.hpp"
#include "Grass.hpp"

namespace landscape
{

namespace
{
constexpr const char PROGRAM_NAME[] = "terrain";
constexpr const char DEPTH_PROGRAM_NAME[] = "terrain_depth";
constexpr const char ROCK_PROGRAM_NAME[] = "terrain_rock";
constexpr const char ROCK_DEPTH_PROGRAM_NAME[] = "terrain_rock_depth";
constexpr const char LIGHTING_PROGRAM_NAME[] = "terrain_lighting";
constexpr const char DECAL_PROGRAM_NAME[] = "terrain_decal";
constexpr const char SKY_PROGRAM_NAME[] = "terrain_sky";
constexpr const char GRASS_PROGRAM_NAME[] = "terrain_grass";
constexpr const char WATER_PROGRAM_NAME[] = "terrain_water";
constexpr const char SHADOW_TERRAIN_PROGRAM_NAME[] = "terrain_shadow";
constexpr const char SHADOW_ROCK_PROGRAM_NAME[] = "rock_shadow";
constexpr std::uint32_t ROCK_VERTICES = 20 * 4 * 3;
constexpr std::uint32_t ROCK_INSTANCES = 10 * 8;
constexpr vk::Format DEPTH_FORMAT = vk::Format::eD32Sfloat;
constexpr std::array MATERIALS{"sand", "grass", "rock", "snow"};
constexpr std::array DECAL_POSITIONS{
  glm::vec2{39.0f, 82.0f},
  glm::vec2{40.0f, 71.0f},
  glm::vec2{42.0f, 57.0f},
  glm::vec2{45.0f, 43.0f},
  glm::vec2{40.0f, 28.0f},
};

struct DecalPushConstants
{
  glm::mat4 localFromWorld;
  glm::vec4 tintOpacity;
  glm::vec4 roughNormal;
};

static_assert(sizeof(DecalPushConstants) == 96);

class Context
{
public:
  explicit Context(std::span<const char* const> required_extensions)
  {
    const std::array deviceExtensions{VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    etna::initialize(etna::InitParams{
      .applicationName = "Deferred",
      .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
      .instanceExtensions = required_extensions,
      .deviceExtensions = deviceExtensions,
      .physicalDeviceIndexOverride = {},
      .numFramesInFlight = 1,
    });
  }

  ~Context() { etna::shutdown(); }

  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  etna::GlobalContext& get() const { return etna::get_context(); }

  void waitIdle() const { ETNA_CHECK_VK_RESULT(get().getDevice().waitIdle()); }
};

class FrameScope
{
public:
  FrameScope() { etna::begin_frame(); }
  ~FrameScope() { etna::end_frame(); }

  FrameScope(const FrameScope&) = delete;
  FrameScope& operator=(const FrameScope&) = delete;
};
} // namespace

struct Renderer::Impl
{
  Impl(OsWindowingManager& windowing, OsWindow& os_window)
    : graphicsContext{windowing.getRequiredVulkanInstanceExtensions()}
    , window{os_window}
    , commandManager{graphicsContext.get().createPerFrameCmdMgr()}
    , oneShotCommands{graphicsContext.get().createOneShotCmdMgr()}
    , transferHelper{etna::BlockingTransferHelper::CreateInfo{.stagingSize = 4 * 1024 * 1024}}
    , swapchain{graphicsContext.get().createWindow(etna::Window::CreateInfo{
        .surface = window.createVkSurface(graphicsContext.get().getInstance()),
      })}
    , heightSampler{etna::Sampler::CreateInfo{.name = "terrain_height_sampler"}}
    , screenSampler{etna::Sampler::CreateInfo{
        .filter = vk::Filter::eNearest,
        .name = "deferred_screen_sampler",
      }}
    , materialSampler{etna::Sampler::CreateInfo{
        .addressMode = vk::SamplerAddressMode::eRepeat,
        .name = "terrain_material_sampler",
        .maxLod = VK_LOD_CLAMP_NONE,
      }}
    , skybox{}
    , postProcess{transferHelper, *oneShotCommands}
    , shadowMap{}
    , grass{transferHelper, *oneShotCommands}
    , uniformBuffer{graphicsContext.get().createBuffer(etna::Buffer::CreateInfo{
        .size = sizeof(ShaderParams),
        .bufferUsage =
          vk::BufferUsageFlagBits::eUniformBuffer | vk::BufferUsageFlagBits::eTransferDst,
        .name = "terrain_uniforms",
      })}
    , heightMap{graphicsContext.get().createImage(etna::Image::CreateInfo{
        .extent = vk::Extent3D{HEIGHT_MAP_SIZE, HEIGHT_MAP_SIZE, 1},
        .name = "terrain_heightmap",
        .format = vk::Format::eR32Sfloat,
        .imageUsage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst,
      })}
  {
    windowSize = window.getResolution();
    renderSize = createSwapchain(windowSize);
    postProcess.setOutputFormat(swapchain->getCurrentFormat());
    postProcess.resize(vk::Extent2D{renderSize.x, renderSize.y});
    createDepthBuffer();
    createGbuffer();
    createMesh();
    regenerateHeightMap();
    placementMask = loadPlacementMask("placement.png");
    albedo = loadMaterialArray("albedo", vk::Format::eR8G8B8A8Srgb, 4);
    roughness = loadMaterialArray("roughness", vk::Format::eR8Unorm, 1);
    materialHeight = loadMaterialArray("height", vk::Format::eR8Unorm, 1);
    decalAlbedo = loadDecalImage("decal_albedo.png", vk::Format::eR8G8B8A8Srgb);
    decalNormal = loadDecalImage("decal_normal.png", vk::Format::eR8G8B8A8Unorm);
    decalRoughness = loadDecalImage("decal_roughness.png", vk::Format::eR8G8B8A8Unorm);

    const std::filesystem::path shaderDirectory{DEFERRED_SHADERS_ROOT};
    etna::create_program(
      PROGRAM_NAME, {shaderDirectory / "terrain.vert.spv", shaderDirectory / "terrain.frag.spv"});
    etna::create_program(
      DEPTH_PROGRAM_NAME,
      {shaderDirectory / "terrain.vert.spv", shaderDirectory / "depth.frag.spv"});
    etna::create_program(
      ROCK_PROGRAM_NAME, {shaderDirectory / "rock.vert.spv", shaderDirectory / "rock.frag.spv"});
    etna::create_program(
      ROCK_DEPTH_PROGRAM_NAME,
      {shaderDirectory / "rock.vert.spv", shaderDirectory / "depth.frag.spv"});
    etna::create_program(
      LIGHTING_PROGRAM_NAME,
      {shaderDirectory / "lighting.vert.spv", shaderDirectory / "lighting.frag.spv"});
    etna::create_program(
      DECAL_PROGRAM_NAME, {shaderDirectory / "decal.vert.spv", shaderDirectory / "decal.frag.spv"});
    etna::create_program(
      SKY_PROGRAM_NAME, {shaderDirectory / "sky.vert.spv", shaderDirectory / "sky.frag.spv"});
    etna::create_program(
      GRASS_PROGRAM_NAME, {shaderDirectory / "grass.vert.spv", shaderDirectory / "grass.frag.spv"});
    etna::create_program(
      WATER_PROGRAM_NAME, {shaderDirectory / "water.vert.spv", shaderDirectory / "water.frag.spv"});
    etna::create_program(
      SHADOW_TERRAIN_PROGRAM_NAME,
      {shaderDirectory / "terrain_shadow.vert.spv", shaderDirectory / "depth.frag.spv"});
    etna::create_program(
      SHADOW_ROCK_PROGRAM_NAME,
      {shaderDirectory / "rock_shadow.vert.spv", shaderDirectory / "depth.frag.spv"});
    const auto queueFamilies = graphicsContext.get().getPhysicalDevice().getQueueFamilyProperties();
    timestampValidBits =
      queueFamilies[graphicsContext.get().getQueueFamilyIdx()].timestampValidBits;
    timingSupported = timestampValidBits > 0;
    if (timingSupported)
    {
      timingPool = etna::unwrap_vk_result(graphicsContext.get().getDevice().createQueryPoolUnique(
        vk::QueryPoolCreateInfo{.queryType = vk::QueryType::eTimestamp, .queryCount = 2}));
      timestampPeriod =
        graphicsContext.get().getPhysicalDevice().getProperties().limits.timestampPeriod;
    }
    createPipeline();
    createGui();
  }

  ~Impl()
  {
    graphicsContext.waitIdle();
    destroyGui();
  }

  void draw(const Camera& camera, float time)
  {
    const auto currentSize = window.getResolution();
    if (currentSize.x == 0 || currentSize.y == 0)
    {
      return;
    }
    if (currentSize != windowSize)
    {
      recreateSwapchain(currentSize);
    }

    auto command = commandManager->acquireNext();
    readGpuTiming();
    drawGui();
    if (settings.packedGbuffer != gbufferIsPacked)
    {
      graphicsContext.waitIdle();
      gbufferIsPacked = settings.packedGbuffer;
      createGbuffer();
      createPipeline();
    }
    const FrameScope frame;
    auto backbuffer = swapchain->acquireNext();
    if (!backbuffer)
    {
      recreateSwapchain(currentSize);
      return;
    }

    recordFrame(command, backbuffer->image, backbuffer->view, makeShaderParams(camera, time));
    auto ready = commandManager->submit(
      command, backbuffer->available, std::move(backbuffer->readyForPresent));
    if (!swapchain->present(ready, backbuffer->view))
    {
      recreateSwapchain(currentSize);
    }
  }

  glm::uvec2 createSwapchain(glm::uvec2 size)
  {
    const auto extent = swapchain->recreateSwapchain(etna::Window::DesiredProperties{
      .resolution = {size.x, size.y},
      .vsync = true,
      .numFramesInFlight = static_cast<std::uint32_t>(commandManager->getCmdBufferCount()),
    });
    return {extent.width, extent.height};
  }

  void recreateSwapchain(glm::uvec2 size)
  {
    postProcess.resize(vk::Extent2D{renderSize.x, renderSize.y});
    graphicsContext.waitIdle();
    const auto oldFormat = swapchain->getCurrentFormat();
    renderSize = createSwapchain(size);
    windowSize = size;
    timingSamples = {};
    timingAverageMs = {};
    timingPending = false;
    createDepthBuffer();
    createGbuffer();
    if (oldFormat != swapchain->getCurrentFormat())
    {
      createPipeline();
      destroyGui();
      createGui();
    }
  }

  void createDepthBuffer()
  {
    depth = graphicsContext.get().createImage(etna::Image::CreateInfo{
      .extent = vk::Extent3D{renderSize.x, renderSize.y, 1},
      .name = "terrain_depth",
      .format = DEPTH_FORMAT,
      .imageUsage =
        vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled,
    });
  }

  void createGbuffer()
  {
    const auto format =
      gbufferIsPacked ? vk::Format::eR8G8B8A8Unorm : vk::Format::eR16G16B16A16Sfloat;
    const auto normalFormat =
      gbufferIsPacked ? vk::Format::eR8G8Unorm : vk::Format::eR16G16B16A16Sfloat;
    const auto normalFeatures = graphicsContext.get()
                                  .getPhysicalDevice()
                                  .getFormatProperties(normalFormat)
                                  .optimalTilingFeatures;
    if (!(normalFeatures & vk::FormatFeatureFlagBits::eColorAttachmentBlend))
    {
      throw std::runtime_error{"G-buffer normal format does not support blending"};
    }
    const auto usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled;
    const auto extent = vk::Extent3D{renderSize.x, renderSize.y, 1};
    gbufferAlbedo = graphicsContext.get().createImage(etna::Image::CreateInfo{
      .extent = extent, .name = "gbuffer_albedo", .format = format, .imageUsage = usage});
    gbufferNormal = graphicsContext.get().createImage(etna::Image::CreateInfo{
      .extent = extent, .name = "gbuffer_normal", .format = normalFormat, .imageUsage = usage});
    gbufferMaterial = graphicsContext.get().createImage(etna::Image::CreateInfo{
      .extent = extent, .name = "gbuffer_material", .format = format, .imageUsage = usage});
  }

  void createMesh()
  {
    const auto grid = generate_grid();
    vertexBuffer = graphicsContext.get().createBuffer(etna::Buffer::CreateInfo{
      .size = grid.vertices.size() * sizeof(glm::vec2),
      .bufferUsage = vk::BufferUsageFlagBits::eVertexBuffer | vk::BufferUsageFlagBits::eTransferDst,
      .name = "terrain_vertices",
    });
    indexBuffer = graphicsContext.get().createBuffer(etna::Buffer::CreateInfo{
      .size = grid.indices.size() * sizeof(std::uint32_t),
      .bufferUsage = vk::BufferUsageFlagBits::eIndexBuffer | vk::BufferUsageFlagBits::eTransferDst,
      .name = "terrain_indices",
    });
    transferHelper.uploadBuffer<glm::vec2>(*oneShotCommands, vertexBuffer, 0, grid.vertices);
    transferHelper.uploadBuffer<std::uint32_t>(*oneShotCommands, indexBuffer, 0, grid.indices);
    indexCount = static_cast<std::uint32_t>(grid.indices.size());

    auto command = oneShotCommands->start();
    ETNA_CHECK_VK_RESULT(command.begin(vk::CommandBufferBeginInfo{}));
    const vk::MemoryBarrier2 barrier{
      .srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
      .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
      .dstStageMask = vk::PipelineStageFlagBits2::eVertexInput,
      .dstAccessMask = vk::AccessFlagBits2::eVertexAttributeRead | vk::AccessFlagBits2::eIndexRead,
    };
    command.pipelineBarrier2(
      vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
    ETNA_CHECK_VK_RESULT(command.end());
    oneShotCommands->submitAndWait(command);
  }

  void regenerateHeightMap()
  {
    graphicsContext.waitIdle();
    heightValues = generate_height_map(settings.noise);
    transferHelper.uploadImage(
      *oneShotCommands, heightMap, 0, 0, std::as_bytes(std::span<const float>{heightValues}));
  }

  etna::Image loadMaterialArray(const char* suffix, vk::Format format, int channels)
  {
    const auto formatFeatures =
      graphicsContext.get().getPhysicalDevice().getFormatProperties(format).optimalTilingFeatures;
    const auto requiredFeatures = vk::FormatFeatureFlagBits::eBlitSrc |
      vk::FormatFeatureFlagBits::eBlitDst | vk::FormatFeatureFlagBits::eSampledImageFilterLinear;
    if ((formatFeatures & requiredFeatures) != requiredFeatures)
    {
      throw std::runtime_error{"Material texture format does not support linear blits"};
    }
    etna::Image image;
    glm::ivec2 extent;
    for (std::uint32_t layer = 0; layer < MATERIALS.size(); ++layer)
    {
      const auto path = std::filesystem::path{TERRAIN_ASSETS_ROOT} /
        (std::string{MATERIALS[layer]} + "_" + suffix + ".jpg");
      int width;
      int height;
      int sourceChannels;
      const std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels{
        stbi_load(path.string().c_str(), &width, &height, &sourceChannels, channels),
        &stbi_image_free,
      };
      if (!pixels)
      {
        throw std::runtime_error{"Cannot load texture: " + path.string()};
      }
      if (layer == 0)
      {
        extent = {width, height};
        image = graphicsContext.get().createImage(etna::Image::CreateInfo{
          .extent =
            vk::Extent3D{static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height), 1},
          .name = suffix,
          .format = format,
          .imageUsage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst |
            vk::ImageUsageFlagBits::eTransferSrc,
          .layers = MATERIALS.size(),
          .mipLevels = static_cast<std::size_t>(
            std::bit_width(static_cast<std::uint32_t>(std::max(width, height)))),
        });
      }
      else if (extent != glm::ivec2{width, height})
      {
        throw std::runtime_error{"Material texture dimensions differ: " + path.string()};
      }
      const auto size = static_cast<std::size_t>(width) * height * channels;
      transferHelper.uploadImage(
        *oneShotCommands,
        image,
        0,
        layer,
        std::span<const std::byte>{reinterpret_cast<const std::byte*>(pixels.get()), size});
    }
    generateMaterialMips(image);
    return image;
  }
    etna::Image loadDecalImage(const char* filename, vk::Format format)
  {
    const auto path = std::filesystem::path{TERRAIN_ASSETS_ROOT} / filename;
    int width;
    int height;
    int sourceChannels;
    const std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels{
      stbi_load(path.string().c_str(), &width, &height, &sourceChannels, 4),
      &stbi_image_free,
    };
    if (!pixels)
    {
      throw std::runtime_error{"Cannot load decal texture: " + path.string()};
    }
    auto image = graphicsContext.get().createImage(etna::Image::CreateInfo{
      .extent =
        vk::Extent3D{static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height), 1},
      .name = filename,
      .format = format,
      .imageUsage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst,
    });
    const auto size = static_cast<std::size_t>(width) * height * 4;
    transferHelper.uploadImage(
      *oneShotCommands,
      image,
      0,
      0,
      std::span<const std::byte>{reinterpret_cast<const std::byte*>(pixels.get()), size});
    return image;
  }

    etna::Image loadPlacementMask(const char* filename)
  {
    const auto path = std::filesystem::path{TERRAIN_ASSETS_ROOT} / filename;
    int width;
    int height;
    int sourceChannels;
    const std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels{
      stbi_load(path.string().c_str(), &width, &height, &sourceChannels, 1),
      &stbi_image_free,
    };
    if (!pixels)
    {
      throw std::runtime_error{"Cannot load placement mask: " + path.string()};
    }
    auto image = graphicsContext.get().createImage(etna::Image::CreateInfo{
      .extent =
        vk::Extent3D{static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height), 1},
      .name = filename,
      .format = vk::Format::eR8Unorm,
      .imageUsage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst,
    });
    const auto size = static_cast<std::size_t>(width) * height;
    transferHelper.uploadImage(
      *oneShotCommands,
      image,
      0,
      0,
      std::span<const std::byte>{reinterpret_cast<const std::byte*>(pixels.get()), size});
    return image;
  }

  void readGpuTiming()
  {
    if (!timingSupported || !timingPending)
    {
      return;
    }
    std::array<std::uint64_t, 2> timestamps;
    const auto result = graphicsContext.get().getDevice().getQueryPoolResults(
      timingPool.get(),
      0,
      2,
      sizeof(timestamps),
      timestamps.data(),
      sizeof(std::uint64_t),
      vk::QueryResultFlagBits::e64);
    if (result == vk::Result::eSuccess)
    {
      const auto mode = lastRecordedPacked ? 1u : 0u;
      std::uint64_t elapsedTicks = timestamps[1] - timestamps[0];
      if (timestampValidBits < 64)
      {
        elapsedTicks &= (std::uint64_t{1} << timestampValidBits) - 1;
      }
      const float elapsedMs = static_cast<float>(elapsedTicks) * timestampPeriod * 0.000001f;
      auto& count = timingSamples[mode];
      count = std::min(count + 1u, 120u);
      timingAverageMs[mode] += (elapsedMs - timingAverageMs[mode]) / static_cast<float>(count);
    }
    timingPending = false;
  }

  void generateMaterialMips(etna::Image& image)
  {
    auto command = oneShotCommands->start();
    ETNA_CHECK_VK_RESULT(command.begin(vk::CommandBufferBeginInfo{}));
    vk::ImageMemoryBarrier2 barrier{
      .srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
      .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
      .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
      .dstAccessMask = vk::AccessFlagBits2::eTransferRead | vk::AccessFlagBits2::eTransferWrite,
      .oldLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
      .newLayout = vk::ImageLayout::eGeneral,
      .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
      .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
      .image = image.get(),
      .subresourceRange =
        {vk::ImageAspectFlagBits::eColor, 0, vk::RemainingMipLevels, 0, vk::RemainingArrayLayers},
    };
    command.pipelineBarrier2(
      vk::DependencyInfo{.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier});

    auto extent = image.getExtent();
    for (std::uint32_t mip = 1; mip < image.getMipLevelCount(); ++mip)
    {
      const vk::Extent3D nextExtent{
        std::max(extent.width / 2, 1u), std::max(extent.height / 2, 1u), 1};
      const vk::ImageBlit2 region{
        .srcSubresource =
          {vk::ImageAspectFlagBits::eColor,
           mip - 1,
           0,
           static_cast<std::uint32_t>(MATERIALS.size())},
        .srcOffsets =
          std::array{
            vk::Offset3D{},
            vk::Offset3D{
              static_cast<std::int32_t>(extent.width),
              static_cast<std::int32_t>(extent.height),
              1}},
        .dstSubresource =
          {vk::ImageAspectFlagBits::eColor, mip, 0, static_cast<std::uint32_t>(MATERIALS.size())},
        .dstOffsets =
          std::array{
            vk::Offset3D{},
            vk::Offset3D{
              static_cast<std::int32_t>(nextExtent.width),
              static_cast<std::int32_t>(nextExtent.height),
              1}},
      };
      command.blitImage2(vk::BlitImageInfo2{
        .srcImage = image.get(),
        .srcImageLayout = vk::ImageLayout::eGeneral,
        .dstImage = image.get(),
        .dstImageLayout = vk::ImageLayout::eGeneral,
        .regionCount = 1,
        .pRegions = &region,
        .filter = vk::Filter::eLinear,
      });
      const vk::MemoryBarrier2 mipBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
        .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
        .dstAccessMask = vk::AccessFlagBits2::eTransferRead,
      };
      command.pipelineBarrier2(
        vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &mipBarrier});
      extent = nextExtent;
    }

    barrier.srcAccessMask =
      vk::AccessFlagBits2::eTransferRead | vk::AccessFlagBits2::eTransferWrite;
    barrier.dstStageMask = vk::PipelineStageFlagBits2::eFragmentShader;
    barrier.dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead;
    barrier.oldLayout = vk::ImageLayout::eGeneral;
    barrier.newLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
    command.pipelineBarrier2(
      vk::DependencyInfo{.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier});
    ETNA_CHECK_VK_RESULT(command.end());
    oneShotCommands->submitAndWait(command);
  }

  void createPipeline()
  {
    auto& manager = graphicsContext.get().getPipelineManager();
    const auto gbufferFormat =
      gbufferIsPacked ? vk::Format::eR8G8B8A8Unorm : vk::Format::eR16G16B16A16Sfloat;
    const auto normalFormat =
      gbufferIsPacked ? vk::Format::eR8G8Unorm : vk::Format::eR16G16B16A16Sfloat;
    const auto terrainInput = etna::VertexShaderInputDescription{
      .bindings = {etna::VertexShaderInputDescription::Binding{
        .byteStreamDescription =
          {
            .stride = sizeof(glm::vec2),
            .attributes = {{.format = vk::Format::eR32G32Sfloat, .offset = 0}},
          },
      }},
    };

    terrainDepthPipeline = {};
    terrainDepthPipeline = manager.createGraphicsPipeline(
      DEPTH_PROGRAM_NAME,
      etna::GraphicsPipeline::CreateInfo{
        .vertexShaderInput = terrainInput,
        .fragmentShaderOutput = {.depthAttachmentFormat = DEPTH_FORMAT},
      });
    rockDepthPipeline = {};
    rockDepthPipeline = manager.createGraphicsPipeline(
      ROCK_DEPTH_PROGRAM_NAME,
      etna::GraphicsPipeline::CreateInfo{
        .fragmentShaderOutput = {.depthAttachmentFormat = DEPTH_FORMAT},
      });

    terrainShadowPipeline = {};
    terrainShadowPipeline = manager.createGraphicsPipeline(
      SHADOW_TERRAIN_PROGRAM_NAME,
      etna::GraphicsPipeline::CreateInfo{
        .vertexShaderInput = terrainInput,
        .fragmentShaderOutput = {.depthAttachmentFormat = ShadowMap::DEPTH_FORMAT},
      });
    rockShadowPipeline = {};
    rockShadowPipeline = manager.createGraphicsPipeline(
      SHADOW_ROCK_PROGRAM_NAME,
      etna::GraphicsPipeline::CreateInfo{
        .fragmentShaderOutput = {.depthAttachmentFormat = ShadowMap::DEPTH_FORMAT},
      });

    etna::GraphicsPipeline::CreateInfo gbufferInfo;
    gbufferInfo.vertexShaderInput = terrainInput;
    gbufferInfo.depthConfig.depthWriteEnable = vk::False;
    gbufferInfo.depthConfig.depthCompareOp = vk::CompareOp::eEqual;
    gbufferInfo.fragmentShaderOutput.colorAttachmentFormats = {
      gbufferFormat, normalFormat, gbufferFormat};
    gbufferInfo.fragmentShaderOutput.depthAttachmentFormat = DEPTH_FORMAT;
    const auto defaultBlend = gbufferInfo.blendingConfig.attachments.front();
    gbufferInfo.blendingConfig.attachments = {defaultBlend, defaultBlend, defaultBlend};
    pipeline = {};
    pipeline = manager.createGraphicsPipeline(PROGRAM_NAME, gbufferInfo);
    gbufferInfo.vertexShaderInput = {};
    rockPipeline = {};
    rockPipeline = manager.createGraphicsPipeline(ROCK_PROGRAM_NAME, gbufferInfo);

    auto blendedAttachment = vk::PipelineColorBlendAttachmentState{
      .blendEnable = vk::True,
      .srcColorBlendFactor = vk::BlendFactor::eSrcAlpha,
      .dstColorBlendFactor = vk::BlendFactor::eOneMinusSrcAlpha,
      .colorBlendOp = vk::BlendOp::eAdd,
      .srcAlphaBlendFactor = vk::BlendFactor::eOne,
      .dstAlphaBlendFactor = vk::BlendFactor::eZero,
      .alphaBlendOp = vk::BlendOp::eAdd,
      .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
        vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA,
    };
    etna::GraphicsPipeline::CreateInfo decalInfo{
      .rasterizationConfig =
        {
          .polygonMode = vk::PolygonMode::eFill,
          .cullMode = vk::CullModeFlagBits::eFront,
          .frontFace = vk::FrontFace::eClockwise,
          .lineWidth = 1.0f,
        },
      .depthConfig = {.depthTestEnable = vk::False, .depthWriteEnable = vk::False},
      .fragmentShaderOutput =
        {.colorAttachmentFormats = {gbufferFormat, normalFormat, gbufferFormat}},
    };
    decalInfo.blendingConfig.attachments = {
      blendedAttachment, blendedAttachment, blendedAttachment};
    decalPipeline = {};
    decalPipeline = manager.createGraphicsPipeline(DECAL_PROGRAM_NAME, decalInfo);

    skyPipeline = {};
    skyPipeline = manager.createGraphicsPipeline(
      SKY_PROGRAM_NAME,
      etna::GraphicsPipeline::CreateInfo{
        .depthConfig = {.depthTestEnable = vk::False, .depthWriteEnable = vk::False},
        .fragmentShaderOutput = {.colorAttachmentFormats = {swapchain->getCurrentFormat()}},
      });
    lightingPipeline = {};
    lightingPipeline = manager.createGraphicsPipeline(
      LIGHTING_PROGRAM_NAME,
      etna::GraphicsPipeline::CreateInfo{
        .depthConfig = {.depthTestEnable = vk::False, .depthWriteEnable = vk::False},
        .fragmentShaderOutput = {.colorAttachmentFormats = {swapchain->getCurrentFormat()}},
      });
    grassPipeline = {};
    grassPipeline = manager.createGraphicsPipeline(
      GRASS_PROGRAM_NAME,
      etna::GraphicsPipeline::CreateInfo{
        .rasterizationConfig = {.cullMode = vk::CullModeFlagBits::eNone, .lineWidth = 1.0f},
        .fragmentShaderOutput =
          {
            .colorAttachmentFormats = {swapchain->getCurrentFormat()},
            .depthAttachmentFormat = DEPTH_FORMAT,
          },
      });
    waterPipeline = {};
    waterPipeline = manager.createGraphicsPipeline(
      WATER_PROGRAM_NAME,
      etna::GraphicsPipeline::CreateInfo{
        .fragmentShaderOutput =
          {
            .colorAttachmentFormats = {swapchain->getCurrentFormat()},
            .depthAttachmentFormat = DEPTH_FORMAT,
          },
      });
  }

  void createGui()
  {
    gui = std::make_unique<ImGuiRenderer>(swapchain->getCurrentFormat());
    ImGuiRenderer::enableImGuiForWindow(window.native());
    ImGui::GetIO().IniFilename = nullptr;
    ImGui::StyleColorsDark();
  }

  void destroyGui()
  {
    const auto context = ImGui::GetCurrentContext();
    gui.reset();
    if (context != nullptr)
    {
      ImGui::DestroyContext(context);
    }
  }

  void drawGui()
  {
    gui->nextFrame();
    ImGui::NewFrame();
    if (ImGui::IsKeyPressed(ImGuiKey_F1, false))
    {
      controlsVisible = !controlsVisible;
    }
    if (controlsVisible)
    {
      drawControls();
    }
    ImGui::Render();
  }

  void drawControls()
  {
    ImGui::SetNextWindowPos(ImVec2{12.0f, 12.0f}, ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2{340.0f, 0.0f}, ImGuiCond_FirstUseEver);
    ImGui::Begin("Deferred");
    ImGui::TextUnformatted("WASD: move, RMB: look, Shift: faster");
    ImGui::TextUnformatted("Q/E: down/up, R: reset, F1: controls");
    if (ImGui::CollapsingHeader("Deferred", ImGuiTreeNodeFlags_DefaultOpen))
    {
      ImGui::Checkbox("Compact G-buffer", &settings.packedGbuffer);
      ImGui::SliderFloat("Decal opacity", &settings.decalOpacity, 0.0f, 1.0f);
      ImGui::SliderFloat("Decal influence", &settings.decalIntensity, 0.0f, 1.0f);
      ImGui::Text("G-buffer: %u bytes/pixel + depth", settings.packedGbuffer ? 10u : 24u);
      if (timingSupported)
      {
        if (timingSamples[1] > 0)
        {
          ImGui::Text("Packed GPU: %.3f ms (%u samples)", timingAverageMs[1], timingSamples[1]);
        }
        if (timingSamples[0] > 0)
        {
          ImGui::Text("Unpacked GPU: %.3f ms (%u samples)", timingAverageMs[0], timingSamples[0]);
        }
      }
      else
      {
        ImGui::TextUnformatted("GPU timestamps unavailable");
      }
    }
    if (ImGui::CollapsingHeader("Noise"))
    {
      ImGui::InputInt("Seed", &noiseDraft.seed);
      ImGui::SliderInt("Octaves", &noiseDraft.octaves, 1, 10);
      ImGui::SliderFloat("Frequency", &noiseDraft.frequency, 0.3f, 12.0f);
      ImGui::SliderFloat("Lacunarity", &noiseDraft.lacunarity, 1.0f, 4.0f);
      ImGui::SliderFloat("Persistence", &noiseDraft.persistence, 0.1f, 0.85f);
      ImGui::SliderFloat("Island radius", &noiseDraft.islandRadius, 0.3f, 1.0f);
      ImGui::SliderFloat("Falloff", &noiseDraft.falloff, 0.05f, 0.8f);
      if (ImGui::Button("Regenerate"))
      {
        settings.noise = noiseDraft;
        regenerateHeightMap();
      }
    }
    if (ImGui::CollapsingHeader("Landscape"))
    {
      ImGui::SliderFloat("Height scale", &settings.heightScale, 5.0f, 120.0f);
      ImGui::SliderFloat("Sea level", &settings.seaLevel, 0.0f, 0.5f);
    }
    if (ImGui::CollapsingHeader("Materials"))
    {
      ImGui::SliderFloat("Tiling", &settings.materialTiling, 1.0f, 80.0f);
      ImGui::SliderFloat("Normal detail", &settings.detailStrength, 0.0f, 4.0f);
      ImGui::SliderFloat("Grass density", &settings.grassDensity, 0.0f, 1.0f);
      ImGui::SliderFloat("Sand height", &settings.sandHeight, 0.0f, 0.4f);
      ImGui::SliderFloat("Grass height", &settings.grassHeight, 0.2f, 0.7f);
      ImGui::SliderFloat("Snow height", &settings.snowHeight, 0.4f, 1.0f);
      ImGui::SliderFloat("Blend width", &settings.blendWidth, 0.01f, 0.25f);
    }
    if (ImGui::CollapsingHeader("Lighting"))
    {
      ImGui::SliderFloat("Sun azimuth", &settings.sunAzimuth, 0.0f, 360.0f);
      ImGui::SliderFloat("Sun elevation", &settings.sunElevation, 5.0f, 90.0f);
      ImGui::SliderFloat("Intensity", &settings.lightIntensity, 0.0f, 10.0f);
      ImGui::SliderFloat("Ambient", &settings.ambient, 0.0f, 1.0f);
      ImGui::SliderFloat("Exposure", &settings.exposure, 0.05f, 2.0f);
      ImGui::ColorEdit3("Sun color", &settings.lightColor.x);
    }
    if (ImGui::CollapsingHeader("Atmosphere", ImGuiTreeNodeFlags_DefaultOpen))
    {
      ImGui::SliderFloat("Fog density", &settings.fogDensity, 0.0f, 10.0f);
      ImGui::SliderFloat("Fog height", &settings.fogHeight, 2.0f, 40.0f);
      ImGui::SliderFloat("Fog variation", &settings.fogPatchiness, 0.0f, 1.0f);
      ImGui::ColorEdit3("Fog color", &settings.fogColor.x);
    }
    if (ImGui::CollapsingHeader("Skybox"))
    {
      ImGui::SliderFloat("Sun azimuth", &skySettings.sunAzimuth, 0.0f, 360.0f);
      ImGui::SliderFloat("Sun elevation", &skySettings.sunElevation, -90.0f, 90.0f);
      ImGui::SliderFloat("Sun intensity", &skySettings.sunIntensity, 0.0f, 10.0f);
      ImGui::ColorEdit3("Sun color", &skySettings.sunColor.x);
      ImGui::SliderFloat("Cloud coverage", &skySettings.coverage, 0.0f, 1.0f);
      ImGui::SliderFloat("Cloud density", &skySettings.density, 0.0f, 1.0f);
      ImGui::SliderFloat("Cloud scale", &skySettings.scale, 0.001f, 0.1f);
      ImGui::SliderFloat("Cloud bottom", &skySettings.cloudBottom, 0.0f, 500.0f);
      ImGui::SliderFloat("Cloud top", &skySettings.cloudTop, 0.0f, 1000.0f);
      ImGui::SliderInt("View steps", &skySettings.viewSteps, 1, 64);
      ImGui::SliderInt("Shadow steps", &skySettings.shadowSteps, 1, 16);
    }
    if (ImGui::CollapsingHeader("Post-processing", ImGuiTreeNodeFlags_DefaultOpen))
    {
      ImGui::Checkbox("Tone mapping", &postSettings.toneMapping);
      ImGui::Checkbox("Color grading", &postSettings.colorGrade);
      ImGui::Checkbox("Shared memory", &postSettings.sharedMemory);
      ImGui::SliderFloat("Exposure bias", &postSettings.exposureBias, -5.0f, 5.0f);
    }
    if (ImGui::CollapsingHeader("Shadows", ImGuiTreeNodeFlags_DefaultOpen))
    {
      int filter = static_cast<int>(shadowFilter);
      ImGui::Combo("Filter", &filter, "Off\0Hard\0PCF\0Variance\0");
      shadowFilter = static_cast<ShadowFilter>(filter);
      ImGui::SliderFloat("Bias", &shadowBias, 0.0001f, 0.01f, "%.5f");
    }
    ImGui::End();
  }

  ShaderParams makeShaderParams(const Camera& camera, float time) const
  {
    const float azimuth = glm::radians(settings.sunAzimuth);
    const float elevation = glm::radians(settings.sunElevation);
    const glm::vec3 sunDirection{
      glm::cos(elevation) * glm::cos(azimuth),
      glm::sin(elevation),
      glm::cos(elevation) * glm::sin(azimuth),
    };
    const auto format = swapchain->getCurrentFormat();
    const bool outputIsSrgb =
      format == vk::Format::eB8G8R8A8Srgb || format == vk::Format::eR8G8B8A8Srgb;
    const auto viewProjection =
      camera.projTm(static_cast<float>(renderSize.x) / renderSize.y) * camera.viewTm();
    const auto lightViewProjection =
      sun_view_projection(sunDirection, settings.worldSize, settings.heightScale);
    return ShaderParams{
      .viewProjection = viewProjection,
      .lightViewProjection = lightViewProjection,
      .cameraWorldSize = glm::vec4{camera.position, settings.worldSize},
      .terrainParams =
        {settings.heightScale, settings.seaLevel, settings.materialTiling, settings.detailStrength},
      .materialHeights =
        {settings.sandHeight, settings.grassHeight, settings.snowHeight, settings.blendWidth},
      .sunDirectionIntensity = glm::vec4{sunDirection, settings.lightIntensity},
      .sunColorAmbient = glm::vec4{settings.lightColor, settings.ambient},
      .fogColorDensity = glm::vec4{settings.fogColor, settings.fogDensity},
      .fogSettings = {settings.fogHeight, settings.fogPatchiness, 0.0f, 0.0f},
      .inverseViewProjection = glm::inverse(viewProjection),
      .renderParams = {time, outputIsSrgb ? 1.0f : 0.0f, settings.exposure, settings.grassDensity},
      .deferredParams =
        {settings.packedGbuffer ? 1.0f : 0.0f,
         settings.decalOpacity,
         settings.decalIntensity,
         static_cast<float>(static_cast<int>(shadowFilter))},
      .shadowParams = {shadowBias, 1.0f / 4096.0f, 0.0f, 0.0f},
      .grassParams = {settings.grassDensity, settings.grassRadius, settings.bladeHeight, 0.0f},
    };
  }

  float terrainHeightAt(glm::vec2 position) const
  {
    const float x = std::clamp(position.x / settings.worldSize + 0.5f, 0.0f, 1.0f) *
      static_cast<float>(HEIGHT_MAP_SIZE - 1);
    const float z = std::clamp(position.y / settings.worldSize + 0.5f, 0.0f, 1.0f) *
      static_cast<float>(HEIGHT_MAP_SIZE - 1);
    const auto x0 = static_cast<std::uint32_t>(x);
    const auto z0 = static_cast<std::uint32_t>(z);
    const auto x1 = std::min(x0 + 1, HEIGHT_MAP_SIZE - 1);
    const auto z1 = std::min(z0 + 1, HEIGHT_MAP_SIZE - 1);
    const auto valueAt = [this](std::uint32_t ix, std::uint32_t iz) {
      return heightValues[static_cast<std::size_t>(iz) * HEIGHT_MAP_SIZE + ix];
    };
    const float bottom = std::lerp(valueAt(x0, z0), valueAt(x1, z0), x - x0);
    const float top = std::lerp(valueAt(x0, z1), valueAt(x1, z1), x - x0);
    return std::lerp(bottom, top, z - z0) * settings.heightScale;
  }

  void drawDecals(vk::CommandBuffer command, vk::DescriptorSet descriptors)
  {
    command.bindPipeline(vk::PipelineBindPoint::eGraphics, decalPipeline.getVkPipeline());
    command.bindDescriptorSets(
      vk::PipelineBindPoint::eGraphics, decalPipeline.getVkPipelineLayout(), 0, {descriptors}, {});
    for (std::size_t i = 0; i < DECAL_POSITIONS.size(); ++i)
    {
      const auto position = DECAL_POSITIONS[i];
      const auto center = glm::vec3{position.x, terrainHeightAt(position) + 0.2f, position.y};
      auto worldFromLocal = glm::translate(glm::mat4{1.0f}, center);
      worldFromLocal =
        glm::rotate(worldFromLocal, static_cast<float>(i) * 0.61f, glm::vec3{0.0f, 1.0f, 0.0f});
      worldFromLocal = glm::scale(worldFromLocal, glm::vec3{5.5f, 4.0f, 5.0f});
      const auto constants = DecalPushConstants{
        .localFromWorld = glm::inverse(worldFromLocal),
        .tintOpacity = {0.7f, 1.35f, 0.75f, 1.0f},
        .roughNormal = {0.88f, 0.7f, 0.0f, 0.0f},
      };
      command.pushConstants(
        decalPipeline.getVkPipelineLayout(),
        vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
        0,
        sizeof(constants),
        &constants);
      command.draw(36, 1, 0, 0);
    }
  }
    void recordFrame(
    vk::CommandBuffer command,
    vk::Image backbuffer,
    vk::ImageView backbuffer_view,
    const ShaderParams& params)
  {
    ETNA_CHECK_VK_RESULT(command.begin(vk::CommandBufferBeginInfo{}));
    if (timingSupported)
    {
      command.resetQueryPool(timingPool.get(), 0, 2);
    }
    etna::set_state(
      command,
      uniformBuffer.get(),
      vk::PipelineStageFlagBits2::eTransfer,
      vk::AccessFlagBits2::eTransferWrite);
    etna::flush_barriers(command);
    command.updateBuffer(uniformBuffer.get(), 0, sizeof(params), &params);
    etna::set_state(
      command,
      uniformBuffer.get(),
      vk::PipelineStageFlagBits2::eVertexShader | vk::PipelineStageFlagBits2::eFragmentShader,
      vk::AccessFlagBits2::eUniformRead);

    // Bake skybox if settings changed
    skybox.bake(command, skySettings);

    const auto program = etna::get_shader_program(PROGRAM_NAME);
    const etna::Image::ViewParams arrayView{.type = vk::ImageViewType::e2DArray};
    const auto descriptors = etna::create_descriptor_set(
      program.getDescriptorLayoutId(0),
      command,
      {
        etna::Binding{0, uniformBuffer.genBinding()},
        etna::Binding{
          1, heightMap.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{
          2,
          albedo.genBinding(
            materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal, arrayView)},
        etna::Binding{
          3,
          roughness.genBinding(
            materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal, arrayView)},
        etna::Binding{
          4,
          materialHeight.genBinding(
            materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal, arrayView)},
      });
    const auto depthDescriptors = etna::create_descriptor_set(
      etna::get_shader_program(DEPTH_PROGRAM_NAME).getDescriptorLayoutId(0),
      command,
      {
        etna::Binding{0, uniformBuffer.genBinding()},
        etna::Binding{
          1, heightMap.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{
          2,
          albedo.genBinding(
            materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal, arrayView)},
        etna::Binding{
          3,
          roughness.genBinding(
            materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal, arrayView)},
        etna::Binding{
          4,
          materialHeight.genBinding(
            materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal, arrayView)},
      });
    const auto rockDepthDescriptors = etna::create_descriptor_set(
      etna::get_shader_program(ROCK_DEPTH_PROGRAM_NAME).getDescriptorLayoutId(0),
      command,
      {
        etna::Binding{0, uniformBuffer.genBinding()},
        etna::Binding{
          1, heightMap.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{
          2,
          albedo.genBinding(
            materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal, arrayView)},
        etna::Binding{
          3,
          roughness.genBinding(
            materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal, arrayView)},
        etna::Binding{
          4,
          materialHeight.genBinding(
            materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal, arrayView)},
      });
    const auto rockDescriptors = etna::create_descriptor_set(
      etna::get_shader_program(ROCK_PROGRAM_NAME).getDescriptorLayoutId(0),
      command,
      {
        etna::Binding{0, uniformBuffer.genBinding()},
        etna::Binding{
          1, heightMap.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{
          2,
          albedo.genBinding(
            materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal, arrayView)},
        etna::Binding{
          3,
          roughness.genBinding(
            materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal, arrayView)},
        etna::Binding{
          4,
          materialHeight.genBinding(
            materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal, arrayView)},
      });
    const auto skyProgram = etna::get_shader_program(SKY_PROGRAM_NAME);
    const auto skyDescriptors = etna::create_descriptor_set(
      skyProgram.getDescriptorLayoutId(0),
      command,
      {
        etna::Binding{0, uniformBuffer.genBinding()},
        etna::Binding{1, skybox.binding()},
      });
    const auto grassProgram = etna::get_shader_program(GRASS_PROGRAM_NAME);
    const auto grassDescriptors = etna::create_descriptor_set(
      grassProgram.getDescriptorLayoutId(0),
      command,
      {
        etna::Binding{0, uniformBuffer.genBinding()},
        etna::Binding{
          1, heightMap.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{2, grass.instanceBinding()},
      });
    const auto waterProgram = etna::get_shader_program(WATER_PROGRAM_NAME);
    const auto waterDescriptors = etna::create_descriptor_set(
      waterProgram.getDescriptorLayoutId(0),
      command,
      {
        etna::Binding{0, uniformBuffer.genBinding()},
        etna::Binding{
          1, heightMap.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
      });
    const vk::Rect2D rect{{0, 0}, {renderSize.x, renderSize.y}};
    const auto bindProgram =
      [&](const etna::GraphicsPipeline& selected, vk::DescriptorSet selected_descriptors) {
        command.bindPipeline(vk::PipelineBindPoint::eGraphics, selected.getVkPipeline());
        command.bindDescriptorSets(
          vk::PipelineBindPoint::eGraphics,
          selected.getVkPipelineLayout(),
          0,
          {selected_descriptors},
          {});
      };

    // === Проход карты теней ===
    if (shadowFilter != ShadowFilter::Off)
    {
      const auto shadowTarget = shadowMap.beginDepthPass(command);
      bindProgram(terrainShadowPipeline, depthDescriptors.getVkSet());
      command.bindVertexBuffers(0, {vertexBuffer.get()}, {0});
      command.bindIndexBuffer(indexBuffer.get(), 0, vk::IndexType::eUint32);
      command.drawIndexed(indexCount, 1, 0, 0, 0);
      bindProgram(rockShadowPipeline, rockDepthDescriptors.getVkSet());
      command.draw(ROCK_VERTICES, ROCK_INSTANCES, 0, 0);
      etna::set_state(
        command,
        shadowMap.depthImage(),
        vk::PipelineStageFlagBits2::eFragmentShader,
        vk::AccessFlagBits2::eShaderSampledRead,
        vk::ImageLayout::eShaderReadOnlyOptimal,
        vk::ImageAspectFlagBits::eDepth);
      etna::flush_barriers(command);
      if (shadowFilter == ShadowFilter::Variance)
      {
        shadowMap.filterMoments(command);
        etna::set_state(
          command,
          shadowMap.momentsImage(),
          vk::PipelineStageFlagBits2::eFragmentShader,
          vk::AccessFlagBits2::eShaderSampledRead,
          vk::ImageLayout::eShaderReadOnlyOptimal,
          vk::ImageAspectFlagBits::eColor);
        etna::flush_barriers(command);
      }
    }

    {
      const etna::RenderTargetState depthTargets{
        command,
        rect,
        {},
        {.image = depth.get(), .view = depth.getView({})},
      };
      bindProgram(terrainDepthPipeline, depthDescriptors.getVkSet());
      command.bindVertexBuffers(0, {vertexBuffer.get()}, {0});
      command.bindIndexBuffer(indexBuffer.get(), 0, vk::IndexType::eUint32);
      command.drawIndexed(indexCount, 1, 0, 0, 0);
      bindProgram(rockDepthPipeline, rockDepthDescriptors.getVkSet());
      command.draw(ROCK_VERTICES, ROCK_INSTANCES, 0, 0);
    }

    if (timingSupported)
    {
      command.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, timingPool.get(), 0);
    }
    {
      const etna::RenderTargetState gbufferTargets{
        command,
        rect,
        {
          {.image = gbufferAlbedo.get(), .view = gbufferAlbedo.getView({})},
          {.image = gbufferNormal.get(), .view = gbufferNormal.getView({})},
          {.image = gbufferMaterial.get(), .view = gbufferMaterial.getView({})},
        },
        {.image = depth.get(), .view = depth.getView({}), .loadOp = vk::AttachmentLoadOp::eLoad},
      };
      bindProgram(pipeline, descriptors.getVkSet());
      command.bindVertexBuffers(0, {vertexBuffer.get()}, {0});
      command.bindIndexBuffer(indexBuffer.get(), 0, vk::IndexType::eUint32);
      command.drawIndexed(indexCount, 1, 0, 0, 0);
      bindProgram(rockPipeline, rockDescriptors.getVkSet());
      command.draw(ROCK_VERTICES, ROCK_INSTANCES, 0, 0);
    }
    if (timingSupported)
    {
      command.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, timingPool.get(), 1);
      timingPending = true;
      lastRecordedPacked = gbufferIsPacked;
    }

    const auto decalDescriptors = etna::create_descriptor_set(
      etna::get_shader_program(DECAL_PROGRAM_NAME).getDescriptorLayoutId(0),
      command,
      {
        etna::Binding{0, uniformBuffer.genBinding()},
        etna::Binding{
          1, depth.genBinding(screenSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{
          2, decalAlbedo.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{
          3, decalNormal.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{
          4,
          decalRoughness.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
      });
    {
      const etna::RenderTargetState decalTargets{
        command,
        rect,
        {
          {.image = gbufferAlbedo.get(),
           .view = gbufferAlbedo.getView({}),
           .loadOp = vk::AttachmentLoadOp::eLoad},
          {.image = gbufferNormal.get(),
           .view = gbufferNormal.getView({}),
           .loadOp = vk::AttachmentLoadOp::eLoad},
          {.image = gbufferMaterial.get(),
           .view = gbufferMaterial.getView({}),
           .loadOp = vk::AttachmentLoadOp::eLoad},
        },
        {},
      };
      drawDecals(command, decalDescriptors.getVkSet());
    }

    const auto lightingDescriptors = etna::create_descriptor_set(
      etna::get_shader_program(LIGHTING_PROGRAM_NAME).getDescriptorLayoutId(0),
      command,
      {
        etna::Binding{0, uniformBuffer.genBinding()},
        etna::Binding{
          1,
          gbufferAlbedo.genBinding(screenSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{
          2,
          gbufferNormal.genBinding(screenSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{
          3,
          gbufferMaterial.genBinding(screenSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{
          4, depth.genBinding(screenSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{5, shadowMap.depthBinding()},
        etna::Binding{6, shadowMap.momentsBinding()},
      });
    {
      const etna::RenderTargetState finalTargets{
        command,
        rect,
        {{.image = postProcess.hdrImage(), .view = postProcess.hdrView()}},
        {},
      };
      bindProgram(skyPipeline, skyDescriptors.getVkSet());
      command.draw(3, 1, 0, 0);
      bindProgram(lightingPipeline, lightingDescriptors.getVkSet());
      command.draw(3, 1, 0, 0);
    }
    {
      const etna::RenderTargetState forwardTargets{
        command,
        rect,
        {{.image = postProcess.hdrImage(), .view = postProcess.hdrView(), .loadOp = vk::AttachmentLoadOp::eLoad}},
        {.image = depth.get(), .view = depth.getView({}), .loadOp = vk::AttachmentLoadOp::eLoad},
      };
      bindProgram(waterPipeline, waterDescriptors.getVkSet());
      command.draw(6, 1, 0, 0);

      grass.generate(
        command,
        uniformBuffer,
        heightMap.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal),
        placementMask.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal),
        params.viewProjection,
        Grass::MAX_RADIUS);
      bindProgram(grassPipeline, grassDescriptors.getVkSet());
      grass.draw(command);
    }
    postProcess.analyze(command, postSettings, static_cast<float>(1.0f / 60.0f));
    postProcess.draw(command, backbuffer, backbuffer_view, postSettings);
    gui->render(command, rect, backbuffer, backbuffer_view, ImGui::GetDrawData());
    etna::set_state(
      command,
      backbuffer,
      vk::PipelineStageFlagBits2::eColorAttachmentOutput,
      {},
      vk::ImageLayout::ePresentSrcKHR,
      vk::ImageAspectFlagBits::eColor);
    etna::flush_barriers(command);
    ETNA_CHECK_VK_RESULT(command.end());
  }

  Context graphicsContext;
  OsWindow& window;
  std::unique_ptr<etna::PerFrameCmdMgr> commandManager;
  std::unique_ptr<etna::OneShotCmdMgr> oneShotCommands;
  etna::BlockingTransferHelper transferHelper;
  std::unique_ptr<etna::Window> swapchain;
  etna::Sampler heightSampler;
  etna::Sampler screenSampler;
  etna::Sampler materialSampler;
  Skybox skybox;
  PostProcess postProcess;
  PostSettings postSettings;
  ShadowMap shadowMap;
  ShadowFilter shadowFilter{ShadowFilter::Pcf};
  float shadowBias{0.001f};
  Grass grass;
  etna::Buffer uniformBuffer;
  etna::Buffer vertexBuffer;
  etna::Buffer indexBuffer;
  etna::Image heightMap;
  etna::Image placementMask;
  etna::Image albedo;
  etna::Image roughness;
  etna::Image materialHeight;
  etna::Image decalAlbedo;
  etna::Image decalNormal;
  etna::Image decalRoughness;
  etna::Image depth;
  etna::Image gbufferAlbedo;
  etna::Image gbufferNormal;
  etna::Image gbufferMaterial;
  etna::GraphicsPipeline pipeline;
  etna::GraphicsPipeline terrainDepthPipeline;
  etna::GraphicsPipeline rockPipeline;
  etna::GraphicsPipeline rockDepthPipeline;
  etna::GraphicsPipeline terrainShadowPipeline;
  etna::GraphicsPipeline rockShadowPipeline;
  etna::GraphicsPipeline lightingPipeline;
  etna::GraphicsPipeline decalPipeline;
  etna::GraphicsPipeline skyPipeline;
  etna::GraphicsPipeline grassPipeline;
  etna::GraphicsPipeline waterPipeline;
  vk::UniqueQueryPool timingPool;
  std::unique_ptr<ImGuiRenderer> gui;
  Settings settings;
  NoiseSettings noiseDraft;
  SkySettings skySettings;
  std::vector<float> heightValues;
  glm::uvec2 renderSize;
  glm::uvec2 windowSize;
  std::array<float, 2> timingAverageMs{};
  std::array<std::uint32_t, 2> timingSamples{};
  float timestampPeriod{1.0f};
  std::uint32_t timestampValidBits{0};
  std::uint32_t indexCount;
  bool gbufferIsPacked{true};
  bool timingSupported{false};
  bool timingPending{false};
  bool lastRecordedPacked{true};
  bool controlsVisible{true};
};

Renderer::Renderer(OsWindowingManager& windowing, OsWindow& window)
  : impl{std::make_unique<Impl>(windowing, window)}
{
}

Renderer::~Renderer() = default;

void Renderer::draw(const Camera& camera, float time)
{
  impl->draw(camera, time);
}

} // namespace landscape