#version 450
#extension GL_GOOGLE_include_directive : require

#define GRASS_PASS
#include "params.glsl"

layout(location = 0) out vec3 worldPosition;
layout(location = 1) out vec3 bladeNormal;
layout(location = 2) out vec2 bladeUv;
layout(location = 3) flat out float bladeVariation;

float grassHash(vec2 cell)
{
    vec3 point = fract(vec3(cell.xyx) * 0.1031);
    point += dot(point, point.yzx + 33.33);
    return fract((point.x + point.y) * point.z);
}

void main()
{
    const int GRID_SIDE = 97;
    const int BLADES_PER_TUFT = 8;
    const float SPACING = 0.45;
    const vec2 corners[6] = vec2[6](
        vec2(-1.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
        vec2(-1.0, 0.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));

    int tuftIndex = gl_InstanceIndex / BLADES_PER_TUFT;
    int bladeIndex = gl_InstanceIndex % BLADES_PER_TUFT;
    vec2 cell = floor(params.cameraWorldSize.xz / SPACING) +
        vec2(tuftIndex % GRID_SIDE - GRID_SIDE / 2, tuftIndex / GRID_SIDE - GRID_SIDE / 2);
    vec2 randomOffset = vec2(grassHash(cell + 7.0), grassHash(cell + 19.0)) - 0.5;
    vec2 root = (cell + 0.5 + randomOffset * 0.75) * SPACING;
    float variant = grassHash(cell + float(bladeIndex) * vec2(31.7, 19.3));
    float angle = variant * 6.2831853 + float(bladeIndex) * 1.9;
    vec2 across = vec2(cos(angle), sin(angle));
    root += across * (0.04 + 0.06 * grassHash(cell + float(bladeIndex) + 83.0));
    vec2 uv = root / params.cameraWorldSize.w + 0.5;
    float height = textureLod(terrainHeight, uv, 0.0).r;
    vec2 texel = 1.0 / vec2(textureSize(terrainHeight, 0));
    vec2 slope = vec2(
        textureLod(terrainHeight, uv + vec2(texel.x, 0.0), 0.0).r -
            textureLod(terrainHeight, uv - vec2(texel.x, 0.0), 0.0).r,
        textureLod(terrainHeight, uv + vec2(0.0, texel.y), 0.0).r -
            textureLod(terrainHeight, uv - vec2(0.0, texel.y), 0.0).r) *
        params.terrainParams.x / (2.0 * texel * params.cameraWorldSize.w);

    float halfWidth = max(params.materialHeights.w * 0.5, 0.001);
    vec3 transitions = smoothstep(
        params.materialHeights.xyz - halfWidth,
        params.materialHeights.xyz + halfWidth,
        vec3(height));
    float grassWeight = transitions.x * (1.0 - transitions.y) * (1.0 - transitions.z);
    float distanceToCamera = length(root - params.cameraWorldSize.xz);
    float density = clamp(params.renderParams.w, 0.0, 1.0) *
        smoothstep(0.45, 0.85, grassWeight) *
        (1.0 - smoothstep(0.45, 1.0, length(slope)));
    float edgeFade = 1.0 - smoothstep(16.0, 21.0, distanceToCamera);
    bool visible = all(greaterThan(uv, vec2(0.0))) && all(lessThan(uv, vec2(1.0))) &&
        height > params.terrainParams.y + 0.006 && edgeFade > 0.0 &&
        grassHash(cell + 147.0) < density;

    worldPosition = vec3(root.x, height * params.terrainParams.x, root.y);
    bladeNormal = vec3(0.0, 1.0, 0.0);
    bladeUv = vec2(0.0);
    bladeVariation = variant;

    if (!visible)
    {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        return;
    }

    vec2 corner = corners[gl_VertexIndex % 6];
    float along = (float(gl_VertexIndex / 6) + corner.y) * 0.25;
    float bladeHeight = mix(0.25, 0.65, grassHash(cell + float(bladeIndex) * 13.1 + 57.0)) *
        edgeFade;
    float width = mix(0.007, 0.015, variant) * pow(1.0 - along, 0.75);
    float twist = (variant - 0.5) * 0.55 * along;
    vec2 bladeAcross = mat2(cos(twist), sin(twist), -sin(twist), cos(twist)) * across;
    vec2 lean = vec2(-across.y, across.x) * (0.1 + variant * 0.22);
    float wind = sin(params.renderParams.x * 0.48 + dot(root, vec2(0.07, 0.04)));
    lean += vec2(0.045, 0.02) * wind;
    worldPosition += vec3(lean.x, 0.0, lean.y) * bladeHeight * along * along +
        vec3(bladeAcross.x * corner.x * width, bladeHeight * along,
            bladeAcross.y * corner.x * width);
    vec3 tangent = vec3(2.0 * lean.x * along, 1.0, 2.0 * lean.y * along);
    bladeNormal = normalize(cross(vec3(bladeAcross.x, 0.0, bladeAcross.y), tangent));
    bladeUv = vec2(corner.x, along);
    gl_Position = params.viewProjection * vec4(worldPosition, 1.0);
}
