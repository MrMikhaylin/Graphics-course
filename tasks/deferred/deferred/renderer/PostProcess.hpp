#pragma once

#include <etna/BlockingTransferHelper.hpp>
#include <etna/Buffer.hpp>
#include <etna/ComputePipeline.hpp>
#include <etna/GraphicsPipeline.hpp>
#include <etna/Image.hpp>
#include <etna/Sampler.hpp>

namespace landscape
{

struct PostSettings
{
  bool toneMapping{true};
  bool colorGrade{true};
  bool sharedMemory{true};
  float exposureBias{0.0f};
};

class PostProcess
{
public:
  PostProcess(etna::BlockingTransferHelper& transfer_helper, etna::OneShotCmdMgr& commands);

  void resize(vk::Extent2D extent);
  void setOutputFormat(vk::Format format);
  vk::Image hdrImage() const;
  vk::ImageView hdrView() const;
  void analyze(vk::CommandBuffer command, const PostSettings& settings, float delta_time);
  void draw(
    vk::CommandBuffer command,
    vk::Image output,
    vk::ImageView output_view,
    const PostSettings& settings) const;

  static constexpr vk::Format HDR_FORMAT = vk::Format::eB10G11R11UfloatPack32;

private:
  etna::Image hdr;
  etna::Image lut;
  etna::Buffer stats;
  etna::Sampler hdrSampler;
  etna::Sampler lutSampler;
  etna::ComputePipeline rangePipeline;
  etna::ComputePipeline histogramPipeline;
  etna::ComputePipeline exposurePipeline;
  etna::GraphicsPipeline displayPipeline;
  bool outputIsSrgb{false};
  bool initialized{false};
};

} // namespace landscape