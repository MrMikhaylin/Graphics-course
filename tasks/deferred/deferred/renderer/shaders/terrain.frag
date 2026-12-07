#version 450
#extension GL_GOOGLE_include_directive : require

#include "params.glsl"
#include "oct.glsl"

layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec2 terrainUv;
layout(location = 0) out vec4 gAlbedo;
layout(location = 1) out vec4 gNormal;
layout(location = 2) out vec4 gMaterial;

vec4 materialWeights(float height)
{
    float halfWidth = max(params.materialHeights.w * 0.5, 0.001);
    vec3 transition = smoothstep(
        params.materialHeights.xyz - halfWidth,
        params.materialHeights.xyz + halfWidth,
        vec3(height));
    float snow = transition.z;
    float rock = (1.0 - snow) * transition.y;
    float grass = (1.0 - snow) * (1.0 - transition.y) * transition.x;
    float sand = (1.0 - snow) * (1.0 - transition.y) * (1.0 - transition.x);
    return vec4(sand, grass, rock, snow);
}

vec2 terrainSlope()
{
    vec2 texel = 1.0 / vec2(textureSize(terrainHeight, 0));
    float left = texture(terrainHeight, terrainUv - vec2(texel.x, 0.0)).r;
    float right = texture(terrainHeight, terrainUv + vec2(texel.x, 0.0)).r;
    float back = texture(terrainHeight, terrainUv - vec2(0.0, texel.y)).r;
    float front = texture(terrainHeight, terrainUv + vec2(0.0, texel.y)).r;
    vec2 spacing = texel * params.cameraWorldSize.w;
    return vec2(right - left, front - back) * params.terrainParams.x / (2.0 * spacing);
}

vec2 materialSlope(vec2 uv, vec4 weights)
{
    vec2 texel = 1.0 / vec2(textureSize(materialHeight, 0).xy);
    vec2 worldSpacing = texel * params.cameraWorldSize.w / params.terrainParams.z;
    vec2 slope = vec2(0.0);

    for (int layer = 0; layer < 4; ++layer)
    {
        float left = texture(materialHeight, vec3(uv - vec2(texel.x, 0.0), layer)).r;
        float right = texture(materialHeight, vec3(uv + vec2(texel.x, 0.0), layer)).r;
        float back = texture(materialHeight, vec3(uv - vec2(0.0, texel.y), layer)).r;
        float front = texture(materialHeight, vec3(uv + vec2(0.0, texel.y), layer)).r;
        slope += weights[layer] * vec2(right - left, front - back);
    }

    return slope * (0.08 * params.terrainParams.w) / (2.0 * worldSpacing);
}

void main()
{
    float height = texture(terrainHeight, terrainUv).r;
    vec4 weights = materialWeights(height);
    vec2 uv = terrainUv * params.terrainParams.z;
    vec3 albedo = vec3(0.0);
    float roughness = 0.0;

    for (int layer = 0; layer < 4; ++layer)
    {
        vec3 sampleAlbedo = texture(materialAlbedo, vec3(uv, layer)).rgb;

        if (layer == 1)
        {
            float luminance = dot(sampleAlbedo, vec3(0.2126, 0.7152, 0.0722));
            sampleAlbedo = mix(vec3(luminance), sampleAlbedo, 0.45) *
                vec3(0.76, 0.8, 0.67);
        }

        if (layer == 2)
            sampleAlbedo = sampleAlbedo * 0.82 + vec3(0.055, 0.062, 0.065);

        albedo += sampleAlbedo * weights[layer];
        roughness += texture(materialRoughness, vec3(uv, layer)).r * weights[layer];
    }

    vec2 slope = terrainSlope() + materialSlope(uv, weights);
    vec3 normal = normalize(vec3(-slope.x, 1.0, -slope.y));
    gAlbedo = vec4(albedo, 1.0);
    gNormal = params.deferredParams.x > 0.5 ?
        vec4(encodeOct(normal), 0.0, 1.0) :
        vec4(normal * 0.5 + 0.5, 1.0);
    gMaterial = vec4(clamp(roughness, 0.28, 1.0), 0.0, 1.0, 1.0);
}
