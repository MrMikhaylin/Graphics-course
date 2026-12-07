#include "Renderer.hpp"

#include <algorithm>
#include <array>
#include <bit>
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
#include <stb_image.h>

#include "gui/ImGuiRenderer.hpp"
#include "Terrain.hpp"
#include "TerrainData.hpp"

namespace landscape
{

namespace
{
constexpr const char PROGRAM_NAME[] = "terrain";
constexpr const char SKY_PROGRAM_NAME[] = "terrain_sky";
constexpr const char GRASS_PROGRAM_NAME[] = "terrain_grass";
constexpr const char WATER_PROGRAM_NAME[] = "terrain_water";
constexpr std::uint32_t GRASS_VERTICES = 24;
constexpr std::uint32_t GRASS_INSTANCES = 97 * 97 * 8;
constexpr vk::Format DEPTH_FORMAT = vk::Format::eD32Sfloat;
constexpr std::array MATERIALS{"sand", "grass", "rock", "snow"};

class Context
{
public:
  explicit Context(std::span<const char* const> required_extensions)
  {
    const std::array deviceExtensions{VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    etna::initialize(etna::InitParams{
      .applicationName = "Terrain",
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
    , materialSampler{etna::Sampler::CreateInfo{
        .addressMode = vk::SamplerAddressMode::eRepeat,
        .name = "terrain_material_sampler",
        .maxLod = VK_LOD_CLAMP_NONE,
      }}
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
    createDepthBuffer();
    createMesh();
    regenerateHeightMap();
    albedo = loadMaterialArray("albedo", vk::Format::eR8G8B8A8Srgb, 4);
    roughness = loadMaterialArray("roughness", vk::Format::eR8Unorm, 1);
    materialHeight = loadMaterialArray("height", vk::Format::eR8Unorm, 1);

    const std::filesystem::path shaderDirectory{TERRAIN_SHADERS_ROOT};
    etna::create_program(
      PROGRAM_NAME, {shaderDirectory / "terrain.vert.spv", shaderDirectory / "terrain.frag.spv"});
    etna::create_program(
      SKY_PROGRAM_NAME, {shaderDirectory / "sky.vert.spv", shaderDirectory / "sky.frag.spv"});
    etna::create_program(
      GRASS_PROGRAM_NAME, {shaderDirectory / "grass.vert.spv", shaderDirectory / "grass.frag.spv"});
    etna::create_program(
      WATER_PROGRAM_NAME, {shaderDirectory / "water.vert.spv", shaderDirectory / "water.frag.spv"});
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
    drawGui();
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
    graphicsContext.waitIdle();
    const auto oldFormat = swapchain->getCurrentFormat();
    renderSize = createSwapchain(size);
    windowSize = size;
    createDepthBuffer();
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
      .imageUsage = vk::ImageUsageFlagBits::eDepthStencilAttachment,
    });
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
    const auto heights = generate_height_map(settings.noise);
    transferHelper.uploadImage(
      *oneShotCommands, heightMap, 0, 0, std::as_bytes(std::span<const float>{heights}));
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

    // Restore the whole-image layout tracked by Etna after the temporary blit operations.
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
    pipeline = {};
    pipeline = graphicsContext.get().getPipelineManager().createGraphicsPipeline(
      PROGRAM_NAME,
      etna::GraphicsPipeline::CreateInfo{
        .vertexShaderInput =
          {.bindings = {etna::VertexShaderInputDescription::Binding{
             .byteStreamDescription =
               {
                 .stride = sizeof(glm::vec2),
                 .attributes = {{.format = vk::Format::eR32G32Sfloat, .offset = 0}},
               },
           }}},
        .fragmentShaderOutput =
          {
            .colorAttachmentFormats = {swapchain->getCurrentFormat()},
            .depthAttachmentFormat = DEPTH_FORMAT,
          },
      });
    skyPipeline = {};
    skyPipeline = graphicsContext.get().getPipelineManager().createGraphicsPipeline(
      SKY_PROGRAM_NAME,
      etna::GraphicsPipeline::CreateInfo{
        .depthConfig = {.depthTestEnable = vk::False, .depthWriteEnable = vk::False},
        .fragmentShaderOutput =
          {
            .colorAttachmentFormats = {swapchain->getCurrentFormat()},
            .depthAttachmentFormat = DEPTH_FORMAT,
          },
      });
    grassPipeline = {};
    grassPipeline = graphicsContext.get().getPipelineManager().createGraphicsPipeline(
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
    waterPipeline = graphicsContext.get().getPipelineManager().createGraphicsPipeline(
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
    ImGui::Begin("Terrain");
    ImGui::TextUnformatted("WASD: move, RMB: look, Shift: faster");
    ImGui::TextUnformatted("Q/E: down/up, R: reset, F1: controls");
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
    return ShaderParams{
      .viewProjection = viewProjection,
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
    };
  }

  void recordFrame(
    vk::CommandBuffer command,
    vk::Image backbuffer,
    vk::ImageView backbuffer_view,
    const ShaderParams& params)
  {
    ETNA_CHECK_VK_RESULT(command.begin(vk::CommandBufferBeginInfo{}));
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
    const auto skyProgram = etna::get_shader_program(SKY_PROGRAM_NAME);
    const auto skyDescriptors = etna::create_descriptor_set(
      skyProgram.getDescriptorLayoutId(0), command, {etna::Binding{0, uniformBuffer.genBinding()}});
    const auto grassProgram = etna::get_shader_program(GRASS_PROGRAM_NAME);
    const auto grassDescriptors = etna::create_descriptor_set(
      grassProgram.getDescriptorLayoutId(0),
      command,
      {
        etna::Binding{0, uniformBuffer.genBinding()},
        etna::Binding{
          1, heightMap.genBinding(heightSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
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
    {
      const etna::RenderTargetState targets{
        command,
        rect,
        {{.image = backbuffer,
          .view = backbuffer_view,
          .clearColorValue = {0.0f, 0.0f, 0.0f, 1.0f}}},
        {.image = depth.get(), .view = depth.getView({})},
      };
      command.bindPipeline(vk::PipelineBindPoint::eGraphics, skyPipeline.getVkPipeline());
      command.bindDescriptorSets(
        vk::PipelineBindPoint::eGraphics,
        skyPipeline.getVkPipelineLayout(),
        0,
        {skyDescriptors.getVkSet()},
        {});
      command.draw(3, 1, 0, 0);
      command.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline.getVkPipeline());
      command.bindDescriptorSets(
        vk::PipelineBindPoint::eGraphics,
        pipeline.getVkPipelineLayout(),
        0,
        {descriptors.getVkSet()},
        {});
      command.bindVertexBuffers(0, {vertexBuffer.get()}, {0});
      command.bindIndexBuffer(indexBuffer.get(), 0, vk::IndexType::eUint32);
      command.drawIndexed(indexCount, 1, 0, 0, 0);
      command.bindPipeline(vk::PipelineBindPoint::eGraphics, waterPipeline.getVkPipeline());
      command.bindDescriptorSets(
        vk::PipelineBindPoint::eGraphics,
        waterPipeline.getVkPipelineLayout(),
        0,
        {waterDescriptors.getVkSet()},
        {});
      command.draw(6, 1, 0, 0);
      command.bindPipeline(vk::PipelineBindPoint::eGraphics, grassPipeline.getVkPipeline());
      command.bindDescriptorSets(
        vk::PipelineBindPoint::eGraphics,
        grassPipeline.getVkPipelineLayout(),
        0,
        {grassDescriptors.getVkSet()},
        {});
      command.draw(GRASS_VERTICES, GRASS_INSTANCES, 0, 0);
    }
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
  etna::Sampler materialSampler;
  etna::Buffer uniformBuffer;
  etna::Buffer vertexBuffer;
  etna::Buffer indexBuffer;
  etna::Image heightMap;
  etna::Image albedo;
  etna::Image roughness;
  etna::Image materialHeight;
  etna::Image depth;
  etna::GraphicsPipeline pipeline;
  etna::GraphicsPipeline skyPipeline;
  etna::GraphicsPipeline grassPipeline;
  etna::GraphicsPipeline waterPipeline;
  std::unique_ptr<ImGuiRenderer> gui;
  Settings settings;
  NoiseSettings noiseDraft;
  glm::uvec2 renderSize;
  glm::uvec2 windowSize;
  std::uint32_t indexCount;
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
