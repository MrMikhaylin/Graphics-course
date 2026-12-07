#pragma once

#include <memory>

#include "scene/Camera.hpp"
#include "wsi/OsWindowingManager.hpp"

class OsWindow;

namespace landscape
{

class Renderer;

class App
{
public:
  App();
  ~App();

  void run();

private:
  void processInput(float dt);
  void drawFrame();
  void resetCamera();

  OsWindowingManager windowing;
  std::unique_ptr<OsWindow> window;
  std::unique_ptr<Renderer> renderer;
  Camera camera;
  float yaw{};
  float pitch{};
};

} // namespace landscape
