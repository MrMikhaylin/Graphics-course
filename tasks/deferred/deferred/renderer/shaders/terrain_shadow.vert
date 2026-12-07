#version 450
#extension GL_GOOGLE_include_directive : require

#include "params.glsl"

layout(location = 0) in vec2 gridUv;
layout(location = 0) out vec3 worldPosition;
layout(location = 1) out vec2 terrainUv;

void main()
{
    float worldSize = params.cameraWorldSize.w;
    float heightScale = params.terrainParams.x;

    terrainUv = gridUv;
    vec2 position = (gridUv - 0.5) * worldSize;
    float height = textureLod(terrainHeight, gridUv, 0.0).r * heightScale;
    worldPosition = vec3(position.x, height, position.y);

    gl_Position = params.lightViewProjection * vec4(worldPosition, 1.0);
}