#pragma once

#include <memory>

#include "scene/Camera.hpp"
#include "wsi/OsWindow.hpp"
#include "wsi/OsWindowingManager.hpp"
#include "Skybox.hpp"

namespace landscape
{

class Renderer
{
public:
  Renderer(OsWindowingManager& windowing, OsWindow& window);
  ~Renderer();

  Renderer(const Renderer&) = delete;
  Renderer& operator=(const Renderer&) = delete;

  void draw(const Camera& camera, float time);

private:
  struct Impl;

  std::unique_ptr<Impl> impl;
};

} // namespace landscape