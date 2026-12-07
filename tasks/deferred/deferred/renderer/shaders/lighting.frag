#version 450
#extension GL_GOOGLE_include_directive : require

#define SKY_PASS
#include "params.glsl"
#include "fog.glsl"
#include "oct.glsl"

layout(set = 0, binding = 1) uniform sampler2D gAlbedo;
layout(set = 0, binding = 2) uniform sampler2D gNormal;
layout(set = 0, binding = 3) uniform sampler2D gMaterial;
layout(set = 0, binding = 4) uniform sampler2D gDepth;

layout(location = 0) in vec2 clipPosition;
layout(location = 0) out vec4 fragColor;

const float PI = 3.14159265359;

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

void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    float depth = texelFetch(gDepth, pixel, 0).r;
    if (depth >= 1.0)
        discard;

    vec4 albedo = texelFetch(gAlbedo, pixel, 0);
    vec4 encodedNormal = texelFetch(gNormal, pixel, 0);
    vec4 material = texelFetch(gMaterial, pixel, 0);
    vec3 normal = params.deferredParams.x > 0.5 ?
        decodeOct(encodedNormal.xy) :
        normalize(encodedNormal.xyz * 2.0 - 1.0);
    vec4 homogeneousPosition = params.inverseViewProjection *
        vec4(clipPosition, depth, 1.0);
    vec3 worldPosition = homogeneousPosition.xyz / homogeneousPosition.w;

    float roughness = clamp(material.r, 0.28, 1.0);
    float metalness = clamp(material.g, 0.0, 1.0);
    float ambientOcclusion = clamp(material.b, 0.0, 1.0);
    vec3 view = safeNormalize(params.cameraWorldSize.xyz - worldPosition);
    vec3 light = safeNormalize(params.sunDirectionIntensity.xyz);
    vec3 halfway = safeNormalize(view + light);
    float nDotV = clamp(dot(normal, view), 0.0001, 1.0);
    float nDotL = clamp(dot(normal, light), 0.0, 1.0);
    float nDotH = clamp(dot(normal, halfway), 0.0, 1.0);
    float vDotH = clamp(dot(view, halfway), 0.0, 1.0);
    vec3 f0 = mix(vec3(0.04), albedo.rgb, metalness);
    vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - vDotH, 5.0);
    float distribution = distributionGgx(nDotH, roughness);
    float geometry = geometrySchlick(nDotV, roughness) * geometrySchlick(nDotL, roughness);
    vec3 specular = distribution * geometry * fresnel / max(4.0 * nDotV * nDotL, 0.0001);
    vec3 diffuse = (1.0 - fresnel) * (1.0 - metalness) * albedo.rgb / PI;
    vec3 radiance = params.sunColorAmbient.rgb * params.sunDirectionIntensity.w;
    vec3 ambient = albedo.rgb * vec3(0.72, 0.8, 0.9) * params.sunColorAmbient.w *
        ambientOcclusion * (0.75 + 0.25 * max(normal.y, 0.0));
    vec3 color = ambient + (diffuse + specular) * radiance * nDotL;
    vec3 cameraToSurface = worldPosition - params.cameraWorldSize.xyz;
    float distanceToSurface = length(cameraToSurface);
    color = applyAtmosphere(color, cameraToSurface / max(distanceToSurface, 0.0001),
        distanceToSurface);
    fragColor = vec4(atmosphericOutput(color), 1.0);
}
