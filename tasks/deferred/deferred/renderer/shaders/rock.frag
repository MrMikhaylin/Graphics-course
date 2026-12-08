#version 450
#extension GL_GOOGLE_include_directive : require

#include "params.glsl"
#include "oct.glsl"

layout(location = 0) in vec3 worldPosition;
layout(location = 1) flat in vec3 faceNormal;

layout(location = 0) out vec4 gAlbedo;
layout(location = 1) out vec4 gNormal;
layout(location = 2) out vec4 gMaterial;

void main()
{
    vec2 uv = worldPosition.xz * params.terrainParams.z / params.cameraWorldSize.w;
    vec3 albedo = texture(materialAlbedo, vec3(uv, 2.0)).rgb;
    albedo = albedo * 0.82 + vec3(0.05, 0.056, 0.057);
    float roughness = clamp(texture(materialRoughness, vec3(uv, 2.0)).r, 0.42, 1.0);

    vec2 texel = 1.0 / vec2(textureSize(materialHeight, 0).xy);
    float left = texture(materialHeight, vec3(uv - vec2(texel.x, 0.0), 2.0)).r;
    float right = texture(materialHeight, vec3(uv + vec2(texel.x, 0.0), 2.0)).r;
    float back = texture(materialHeight, vec3(uv - vec2(0.0, texel.y), 2.0)).r;
    float front = texture(materialHeight, vec3(uv + vec2(0.0, texel.y), 2.0)).r;
    vec2 worldSpacing = texel * params.cameraWorldSize.w / params.terrainParams.z;
    vec2 detail = vec2(right - left, front - back) *
        (0.01 * params.terrainParams.w) / (2.0 * worldSpacing);
    vec3 normal = normalize(faceNormal + vec3(-detail.x, 0.0, -detail.y));

    gAlbedo = vec4(albedo, 1.0);
    gNormal = params.deferredParams.x > 0.5
        ? vec4(encodeOct(normal), 0.0, 1.0)
        : vec4(normal * 0.5 + 0.5, 1.0);
    gMaterial = vec4(roughness, 0.0, 1.0, 1.0);
}
