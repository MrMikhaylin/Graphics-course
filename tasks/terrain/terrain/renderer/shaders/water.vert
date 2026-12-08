#version 450
#extension GL_GOOGLE_include_directive : require

#define WATER_PASS
#include "params.glsl"

layout(location = 0) out vec3 worldPosition;

void main()
{
    const vec2 corners[6] = vec2[6](
        vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
        vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
    vec2 position = corners[gl_VertexIndex] * params.cameraWorldSize.w * 2.0;
    float seaHeight = params.terrainParams.y * params.terrainParams.x;
    worldPosition = vec3(position.x, seaHeight, position.y);
    gl_Position = params.viewProjection * vec4(worldPosition, 1.0);
}
