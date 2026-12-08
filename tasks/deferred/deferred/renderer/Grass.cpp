#include "Grass.hpp"

#include <array>
#include <cmath>
#include <filesystem>

#include <etna/Etna.hpp>
#include <etna/GlobalContext.hpp>
#include <etna/PipelineManager.hpp>
#include <glm/geometric.hpp>

#include "Terrain.hpp"

namespace landscape
{
namespace
{
constexpr float CELL_SIZE = 0.125f;
constexpr int MAX_HALF_GRID = static_cast<int>(Grass::MAX_RADIUS / CELL_SIZE);
static_assert(MAX_HALF_GRID * CELL_SIZE == Grass::MAX_RADIUS);
constexpr int MAX_SIDE = 2 * MAX_HALF_GRID + 1;
constexpr std::array<std::uint32_t, 21> BLADE_INDICES{0, 1, 2, 2, 1, 3, 2, 3, 4, 4, 3,
                                                      5, 4, 5, 6, 6, 5, 7, 6, 7, 8};
constexpr const char GENERATE[] = "generate_grass";

struct GridParams
{
  std::array<glm::vec4, 6> planes;
  int halfGrid;
  float cellSize;
  int terrainCells;
};

static_assert(sizeof(GridParams) == 108);
} // namespace

Grass::Grass(etna::BlockingTransferHelper& transfer, etna::OneShotCmdMgr& commands)
  : instances{etna::get_context().createBuffer(etna::Buffer::CreateInfo{
      .size = MAX_SIDE * MAX_SIDE * 2 * sizeof(glm::vec4),
      .bufferUsage = vk::BufferUsageFlagBits::eStorageBuffer,
      .name = "visible_grass",
    })}
  , indirect{etna::get_context().createBuffer(etna::Buffer::CreateInfo{
      .size = sizeof(vk::DrawIndexedIndirectCommand),
      .bufferUsage = vk::BufferUsageFlagBits::eIndirectBuffer |
        vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst,
      .name = "grass_indirect",
    })}
  , indices{etna::get_context().createBuffer(etna::Buffer::CreateInfo{
      .size = sizeof(BLADE_INDICES),
      .bufferUsage = vk::BufferUsageFlagBits::eIndexBuffer | vk::BufferUsageFlagBits::eTransferDst,
      .name = "grass_indices",
    })}
{
  transfer.uploadBuffer<std::uint32_t>(commands, indices, 0, BLADE_INDICES);
  etna::create_program(
    GENERATE, {std::filesystem::path{DEFERRED_SHADERS_ROOT} / "place_grass.comp.spv"});
  generation = etna::get_context().getPipelineManager().createComputePipeline(GENERATE, {});
}

void Grass::generate(
  vk::CommandBuffer command,
  const etna::Buffer& uniforms,
  etna::ImageBinding height_map,
  etna::ImageBinding mask,
  const glm::mat4& view_projection,
  float radius) const
{
  const auto rows = glm::transpose(view_projection);
  GridParams grid{
    .planes =
      {rows[3] + rows[0],
       rows[3] - rows[0],
       rows[3] + rows[1],
       rows[3] - rows[1],
       rows[2],
       rows[3] - rows[2]},
    .halfGrid = static_cast<int>(std::ceil(radius / CELL_SIZE)),
    .cellSize = CELL_SIZE,
    .terrainCells = GRID_CELLS,
  };
  for (auto& plane : grid.planes)
  {
    plane /= glm::length(glm::vec3{plane});
  }

  etna::set_state(
    command,
    indirect.get(),
    vk::PipelineStageFlagBits2::eTransfer,
    vk::AccessFlagBits2::eTransferWrite);
  etna::flush_barriers(command);
  const vk::DrawIndexedIndirectCommand args{.indexCount = BLADE_INDICES.size()};
  command.updateBuffer(indirect.get(), 0, sizeof(args), &args);
  const auto descriptors = etna::create_descriptor_set(
    etna::get_shader_program(GENERATE).getDescriptorLayoutId(0),
    command,
    {etna::Binding{0, uniforms.genBinding()},
     etna::Binding{1, height_map},
     etna::Binding{2, mask},
     etna::Binding{3, instances.genBinding()},
     etna::Binding{4, indirect.genBinding()}});
  etna::set_state(
    command,
    indirect.get(),
    vk::PipelineStageFlagBits2::eComputeShader,
    vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite);
  etna::set_state(
    command,
    instances.get(),
    vk::PipelineStageFlagBits2::eComputeShader,
    vk::AccessFlagBits2::eShaderStorageWrite);
  etna::flush_barriers(command);
  command.bindPipeline(vk::PipelineBindPoint::eCompute, generation.getVkPipeline());
  command.bindDescriptorSets(
    vk::PipelineBindPoint::eCompute,
    generation.getVkPipelineLayout(),
    0,
    {descriptors.getVkSet()},
    {});
  command.pushConstants(
    generation.getVkPipelineLayout(), vk::ShaderStageFlagBits::eCompute, 0, sizeof(grid), &grid);
  const auto groups = static_cast<std::uint32_t>((2 * grid.halfGrid + 1 + 7) / 8);
  command.dispatch(groups, groups, 1);

  etna::set_state(
    command,
    indirect.get(),
    vk::PipelineStageFlagBits2::eDrawIndirect,
    vk::AccessFlagBits2::eIndirectCommandRead);
  etna::set_state(
    command,
    instances.get(),
    vk::PipelineStageFlagBits2::eVertexShader,
    vk::AccessFlagBits2::eShaderStorageRead);
  etna::set_state(
    command,
    indices.get(),
    vk::PipelineStageFlagBits2::eIndexInput,
    vk::AccessFlagBits2::eIndexRead);
  etna::flush_barriers(command);
}

etna::BufferBinding Grass::instanceBinding() const
{
  return instances.genBinding();
}

void Grass::draw(vk::CommandBuffer command) const
{
  command.bindIndexBuffer(indices.get(), 0, vk::IndexType::eUint32);
  command.drawIndexedIndirect(indirect.get(), 0, 1, sizeof(vk::DrawIndexedIndirectCommand));
}

} // namespace landscape
