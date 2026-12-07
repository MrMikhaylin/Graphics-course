#version 450
#extension GL_GOOGLE_include_directive : require

#define WATER_PASS
#include "params.glsl"
#include "fog.glsl"
#include "environment.glsl"

layout(location = 0) in vec3 worldPosition;
layout(location = 0) out vec4 fragColor;

vec2 waveSlope(vec2 direction, float frequency, float amplitude, float speed)
{
    float phase = dot(worldPosition.xz, direction) * frequency +
        params.renderParams.x * speed;
    float visibility = 1.0 - smoothstep(0.7, 2.2, fwidth(phase));
    return direction * cos(phase) * amplitude * frequency * visibility;
}

void main()
{
    vec2 uv = worldPosition.xz / params.cameraWorldSize.w + 0.5;
    float bottomHeight = texture(terrainHeight, uv).r * params.terrainParams.x;
    float depth = max(worldPosition.y - bottomHeight, 0.0);
    float shoreline = smoothstep(0.0, 0.65, depth);
    vec2 slope = waveSlope(vec2(0.8, 0.6), 0.5, 0.04, 0.45) +
        waveSlope(vec2(-0.45, 0.893), 0.9, 0.018, -0.6) +
        waveSlope(vec2(0.94, -0.341), 1.7, 0.007, 0.8) +
        waveSlope(vec2(0.28, 0.96), 3.1, 0.0018, -0.9) +
        waveSlope(vec2(-0.6, 0.8), 8.0, 0.0009, 1.2);
    slope *= mix(0.35, 1.0, shoreline);
    vec3 normal = normalize(vec3(-slope.x, 1.0, -slope.y));
    vec3 toCamera = params.cameraWorldSize.xyz - worldPosition;
    float distanceToSurface = length(toCamera);
    vec3 view = toCamera / max(distanceToSurface, 0.0001);
    float nDotV = clamp(dot(normal, view), 0.0, 1.0);
    float fresnel = 0.02 + 0.98 * pow(1.0 - nDotV, 5.0);
    vec3 reflection = environmentColor(reflect(-view, normal));
    vec3 absorption = exp(-depth * vec3(1.1, 0.72, 0.55));
    float bottomDetail = atmosphericNoise(vec3(worldPosition.xz * 0.65, 3.0));
    vec3 bottomColor = vec3(0.013, 0.016, 0.012) * mix(0.7, 1.1, bottomDetail);
    vec3 waterColor = mix(vec3(0.0025, 0.0055, 0.0065), bottomColor, absorption);
    waterColor *= mix(0.75, 1.0, shoreline);
    vec3 color = mix(waterColor, reflection, fresnel);
    color = applyAtmosphere(color, -view, distanceToSurface);
    fragColor = vec4(atmosphericOutput(color), 1.0);
}
