#include "App.hpp"

#include <algorithm>
#include <cmath>

#include <GLFW/glfw3.h>
#include <glm/ext.hpp>
#include <imgui.h>

#include "Renderer.hpp"
#include "wsi/OsWindow.hpp"

namespace landscape
{

App::App()
  : window{windowing.createWindow(OsWindow::CreateInfo{
      .resolution = {1280, 720},
      .resizeable = true,
      .refreshCb = [this]() { drawFrame(); },
      .resizeCb =
        [this](glm::uvec2 size) {
          if (size.x != 0 && size.y != 0)
          {
            drawFrame();
          }
        },
    })}
{
  glfwSetWindowTitle(window->native(), "Deferred");
  resetCamera();
  renderer = std::make_unique<Renderer>(windowing, *window);
}

App::~App() = default;

void App::run()
{
  double lastTime = windowing.getTime();
  while (!window->isBeingClosed())
  {
    const double currentTime = windowing.getTime();
    const float dt = std::clamp(static_cast<float>(currentTime - lastTime), 0.0f, 0.1f);
    lastTime = currentTime;
    windowing.poll();
    processInput(dt);
    if (!window->isBeingClosed())
    {
      drawFrame();
    }
  }
}

void App::processInput(float dt)
{
  auto& keyboard = window->keyboard;
  const auto& io = ImGui::GetIO();
  if (keyboard[KeyboardKey::kEscape] == ButtonState::Rising)
  {
    window->askToClose();
  }

  const bool rightDown = is_held_down(window->mouse[MouseButton::mbRight]);
  window->captureMouse = rightDown && (window->captureMouse || !io.WantCaptureMouse);
  if (window->captureMouse)
  {
    const auto delta = window->mouse.capturedPosDelta;
    yaw -= 0.15f * delta.x;
    pitch = std::clamp(pitch - 0.15f * delta.y, -85.0f, 85.0f);
    camera.rotation = glm::angleAxis(glm::radians(yaw), glm::vec3{0.0f, 1.0f, 0.0f}) *
      glm::angleAxis(glm::radians(pitch), glm::vec3{1.0f, 0.0f, 0.0f});
  }

  if (io.WantCaptureKeyboard)
  {
    return;
  }
  if (keyboard[KeyboardKey::kR] == ButtonState::Rising)
  {
    resetCamera();
  }

  glm::vec3 movement{0.0f};
  if (is_held_down(keyboard[KeyboardKey::kW]))
  {
    movement += camera.forward();
  }
  if (is_held_down(keyboard[KeyboardKey::kS]))
  {
    movement -= camera.forward();
  }
  if (is_held_down(keyboard[KeyboardKey::kD]))
  {
    movement += camera.right();
  }
  if (is_held_down(keyboard[KeyboardKey::kA]))
  {
    movement -= camera.right();
  }
  if (is_held_down(keyboard[KeyboardKey::kE]))
  {
    movement.y += 1.0f;
  }
  if (is_held_down(keyboard[KeyboardKey::kQ]))
  {
    movement.y -= 1.0f;
  }
  const float length = glm::length(movement);
  if (length > 0.0f)
  {
    const float speed = is_held_down(keyboard[KeyboardKey::kLeftShift]) ? 100.0f : 25.0f;
    camera.move(movement * (speed * dt / length));
  }
}

void App::drawFrame()
{
  if (renderer)
  {
    renderer->draw(camera, static_cast<float>(windowing.getTime()));
  }
}

void App::resetCamera()
{
  camera.lookAt({42.0f, 17.0f, 95.0f}, {-12.0f, 15.0f, -28.0f}, {0.0f, 1.0f, 0.0f});
  camera.zNear = 0.1f;
  camera.zFar = 3000.0f;
  const auto direction = camera.forward();
  yaw = glm::degrees(std::atan2(-direction.x, -direction.z));
  pitch = glm::degrees(std::asin(direction.y));
}

} // namespace landscape
