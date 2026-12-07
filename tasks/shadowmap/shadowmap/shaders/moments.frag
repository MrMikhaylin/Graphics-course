#version 450

layout(set = 0, binding = 0) uniform sampler2D shadowDepth;
layout(location = 0) out vec2 moments;

void main()
{
    vec2 texel = 1.0 / vec2(textureSize(shadowDepth, 0));
    vec2 first = (floor(gl_FragCoord.xy) * 4.0 + 1.0) * texel;
    moments = vec2(0.0);
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x)
        {
            vec4 d = textureGather(shadowDepth, first + vec2(x, y) * 2.0 * texel);
            moments += vec2(dot(d, vec4(1.0)), dot(d, d));
        }
    moments /= 16.0;
}
