layout(push_constant) uniform BakeParams
{
    vec4 sunDirectionIntensity;
    vec4 sunColor;
    vec4 cloudLayer;
    vec4 cloudShape;
    ivec4 steps;
} bake;

vec3 cubeDirection(ivec3 pixel, ivec2 size)
{
    vec2 uv = (vec2(pixel.xy) + 0.5) * (2.0 / vec2(size)) - 1.0;
    float u = uv.x;
    float v = uv.y;
    switch (pixel.z)
    {
        case 0: return normalize(vec3(1.0, -v, -u));
        case 1: return normalize(vec3(-1.0, -v, u));
        case 2: return normalize(vec3(u, 1.0, v));
        case 3: return normalize(vec3(u, -1.0, -v));
        case 4: return normalize(vec3(u, -v, 1.0));
        default: return normalize(vec3(-u, -v, -1.0));
    }
}
