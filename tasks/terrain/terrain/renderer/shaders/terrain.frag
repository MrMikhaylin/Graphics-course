#version 450
#extension GL_GOOGLE_include_directive : require

#include "params.glsl"
#include "fog.glsl"

layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec2 terrainUv;
layout(location = 0) out vec4 fragColor;

const float PI = 3.14159265359;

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

float distributionGgx(float nDotH, float roughness)
{
    float alpha = roughness * roughness;
    float alphaSquared = alpha * alpha;
    float denominator = nDotH * nDotH * (alphaSquared - 1.0) + 1.0;
    return alphaSquared / max(PI * denominator * denominator, 0.000001);
}

float geometrySchlick(float nDotDirection, float roughness)
{
    float k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    return nDotDirection / max(nDotDirection * (1.0 - k) + k, 0.000001);
}

vec3 safeNormalize(vec3 value)
{
    return value * inversesqrt(max(dot(value, value), 0.00000001));
}

vec3 shade(vec3 albedo, float roughness, vec3 normal, vec3 f0)
{
    vec3 view = safeNormalize(params.cameraWorldSize.xyz - worldPosition);
    vec3 light = safeNormalize(params.sunDirectionIntensity.xyz);
    vec3 halfway = safeNormalize(view + light);
    float nDotV = clamp(dot(normal, view), 0.0001, 1.0);
    float nDotL = clamp(dot(normal, light), 0.0, 1.0);
    float nDotH = clamp(dot(normal, halfway), 0.0, 1.0);
    float vDotH = clamp(dot(view, halfway), 0.0, 1.0);
    vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - vDotH, 5.0);
    float distribution = distributionGgx(nDotH, roughness);
    float geometry = geometrySchlick(nDotV, roughness) * geometrySchlick(nDotL, roughness);
    vec3 specular = distribution * geometry * fresnel / max(4.0 * nDotV * nDotL, 0.0001);
    vec3 diffuse = (1.0 - fresnel) * albedo / PI;
    vec3 radiance = params.sunColorAmbient.rgb * params.sunDirectionIntensity.w;
    vec3 ambient = albedo * vec3(0.72, 0.8, 0.9) * params.sunColorAmbient.w *
        (0.75 + 0.25 * max(normal.y, 0.0));
    return ambient + (diffuse + specular) * radiance * nDotL;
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
    vec3 color = shade(albedo, clamp(roughness, 0.28, 1.0), normal, vec3(0.04));
    vec3 cameraToSurface = worldPosition - params.cameraWorldSize.xyz;
    float distanceToSurface = length(cameraToSurface);
    color = applyAtmosphere(color, cameraToSurface / max(distanceToSurface, 0.0001),
        distanceToSurface);
    fragColor = vec4(atmosphericOutput(color), 1.0);
}
