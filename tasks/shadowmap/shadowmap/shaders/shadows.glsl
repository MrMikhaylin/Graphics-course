layout(set = 0, binding = 6) uniform sampler2DShadow shadowDepth;
layout(set = 0, binding = 7) uniform sampler2D shadowMoments;

const int SHADOW_OFF = 0;
const int SHADOW_HARD = 1;
const int SHADOW_VARIANCE = 3;

float sunVisibility(vec3 position, float nDotL)
{
    if (params.shadowFilter == SHADOW_OFF)
        return 1.0;

    vec3 ndc = (params.lightViewProjection * vec4(position, 1.0)).xyz;
    vec2 uv = ndc.xy * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) ||
        ndc.z < 0.0 || ndc.z > 1.0)
        return 1.0;

    // Reversed Z moves the receiver toward the light by increasing its depth.
    float receiver = ndc.z + mix(0.00018, 0.00002, clamp(nDotL, 0.0, 1.0));
    if (params.shadowFilter == SHADOW_VARIANCE)
    {
        vec2 moments = textureLod(shadowMoments, uv, 0.0).rg;
        float delta = max(moments.x - receiver, 0.0);
        float variance = max(moments.y - moments.x * moments.x, 0.00000008);
        float probability = variance / (variance + delta * delta);
        return clamp((probability - 0.2) / 0.8, 0.0, 1.0);
    }

    vec2 size = vec2(textureSize(shadowDepth, 0));
    if (params.shadowFilter == SHADOW_HARD)
        return textureLod(shadowDepth, vec3((floor(uv * size) + 0.5) / size, receiver), 0.0);

    float visibility = 0.0;
    for (int y = -2; y <= 2; ++y)
        for (int x = -2; x <= 2; ++x)
            visibility += textureLod(shadowDepth, vec3(uv + vec2(x, y) / size, receiver), 0.0);
    return visibility / 25.0;
}
