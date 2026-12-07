#version 450
#extension GL_GOOGLE_include_directive : require

#define GRASS_PASS
#include "params.glsl"
#include "fog.glsl"

layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 bladeNormal;
layout(location = 2) in vec2 bladeUv;
layout(location = 3) flat in float bladeVariation;
layout(location = 0) out vec4 fragColor;

void main()
{
    vec3 normal = normalize(bladeNormal) * (gl_FrontFacing ? 1.0 : -1.0);
    vec3 light = normalize(params.sunDirectionIntensity.xyz);
    vec3 green = vec3(0.16, 0.185, 0.085);
    vec3 dry = vec3(0.25, 0.205, 0.12);
    vec3 albedo = mix(green, dry, bladeVariation * 0.35 + bladeUv.y * 0.15);
    float vein = 0.85 + 0.15 * (1.0 - smoothstep(0.05, 0.65, abs(bladeUv.x)));
    float occlusion = mix(0.55, 1.0, smoothstep(0.0, 0.35, bladeUv.y));
    float diffuse = max(dot(normal, light), 0.0) + 0.18 * max(-dot(normal, light), 0.0);
    float skyLight = 0.85 + 0.15 * max(normal.y, 0.0);
    vec3 ambient = vec3(0.78, 0.84, 0.9) * params.sunColorAmbient.w * skyLight;
    vec3 direct = params.sunColorAmbient.rgb * params.sunDirectionIntensity.w * diffuse /
        3.14159265;
    vec3 color = albedo * vein * occlusion * (ambient + direct);
    vec3 cameraToSurface = worldPosition - params.cameraWorldSize.xyz;
    float distanceToSurface = length(cameraToSurface);
    color = applyAtmosphere(color, cameraToSurface / max(distanceToSurface, 0.0001),
        distanceToSurface);
    fragColor = vec4(atmosphericOutput(color), 1.0);
}
