#version 450
#extension GL_GOOGLE_include_directive : require

#define SKY_PASS
#include "params.glsl"
#include "fog.glsl"
// #include "environment.glsl"   // можно убрать, если не используется

layout(set = 0, binding = 1) uniform samplerCube skyCubemap;

layout(location = 0) in vec2 clipPosition;
layout(location = 0) out vec4 fragColor;

void main()
{
    vec4 farPoint = params.inverseViewProjection * vec4(clipPosition, 1.0, 1.0);
    vec3 direction = normalize(farPoint.xyz / farPoint.w - params.cameraWorldSize.xyz);
    vec3 sky = texture(skyCubemap, direction).rgb;

    float hazeAngle = clamp(params.fogSettings.x / params.cameraWorldSize.w * 6.8, 0.04, 0.45);
    float horizonHaze = 1.0 - smoothstep(0.0, hazeAngle, max(direction.y, 0.0));
    float hazeStrength = 0.85 * (1.0 - exp(-params.fogColorDensity.w * 0.3));
    sky = mix(sky, params.fogColorDensity.rgb * 0.75, horizonHaze * hazeStrength);
    fragColor = vec4(atmosphericOutput(sky), 1.0);
}