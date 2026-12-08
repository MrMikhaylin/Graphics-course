#version 450
#extension GL_GOOGLE_include_directive : require

#include "luminance.glsl"
#define STATS_ACCESS readonly
#include "statistics.glsl"

layout(set = 0, binding = 0) uniform sampler2D hdrImage;
layout(set = 0, binding = 2) uniform sampler3D colorLut;
layout(location = 0) out vec4 fragColor;

layout(push_constant) uniform DisplayParams
{
    uint toneMapping;
    uint colorGrade;
    uint outputIsSrgb;
    float exposureBias;
} display;

vec3 toSrgb(vec3 color)
{
    color = max(color, vec3(0.0));
    vec3 low = color * 12.92;
    vec3 high = 1.055 * pow(max(color, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(low, high, step(vec3(0.0031308), color));
}

vec3 toLinear(vec3 color)
{
    color = max(color, vec3(0.0));
    vec3 low = color / 12.92;
    vec3 high = pow(max((color + 0.055) / 1.055, vec3(0.0)), vec3(2.4));
    return mix(low, high, step(vec3(0.04045), color));
}

void main()
{
    vec3 color = texelFetch(hdrImage, ivec2(gl_FragCoord.xy), 0).rgb;
    color = max(color, vec3(0.0));

    if (display.toneMapping != 0)
    {
        float exposure = max(stats.exposure, 0.01);
        color *= exposure * exp2(display.exposureBias);
        color /= 1.0 + luminance(color);
    }
    color = clamp(toSrgb(color), 0.0, 1.0);

    if (any(isnan(color)))
        color = vec3(0.0);

    if (display.colorGrade != 0)
{
    color = texture(colorLut, color).rgb;
}
    if (display.outputIsSrgb != 0)
        color = toLinear(color);
    fragColor = vec4(color, 1.0);
}