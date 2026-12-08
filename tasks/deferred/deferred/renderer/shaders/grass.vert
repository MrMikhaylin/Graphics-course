#version 450
#extension GL_GOOGLE_include_directive : require

#define GRASS_PASS
#include "params.glsl"
#include "blade.glsl"

layout(set = 0, binding = 2) readonly buffer VisibleBlades { Blade blades[]; };

layout(location = 0) out vec3 worldPosition;
layout(location = 1) out vec3 bladeNormal;
layout(location = 2) out vec2 bladeUv;
layout(location = 3) flat out float bladeVariation;

void main()
{
    Blade blade = blades[gl_InstanceIndex];

    vec3 root = blade.rootHeight.xyz;
    float bladeHeight = blade.rootHeight.w;
    float angle = blade.directionWidthColor.x;
    float halfWidth = blade.directionWidthColor.z;
    float variant = blade.directionWidthColor.w;

    // 9 вершин: 3 "столбца" (x) × 3 "строки" (y) → 3x3 сетка
    int col = gl_VertexIndex % 3;   // 0, 1, 2 (слева, центр, справа)
    int row = gl_VertexIndex / 3;   // 0, 1, 2 (низ, середина, верх)
    float side = float(col) - 1.0;  // -1, 0, +1
    float along = float(row) / 2.0; // 0, 0.5, 1

    vec2 across = vec2(cos(angle), sin(angle));
    float width = halfWidth * (1.0 - along);
    float twist = (variant - 0.5) * 0.55 * along;
    vec2 bladeAcross = mat2(cos(twist), sin(twist), -sin(twist), cos(twist)) * across;
    vec2 lean = vec2(-across.y, across.x) * (0.1 + variant * 0.22);
    float wind = sin(params.renderParams.x * 0.48 + dot(root.xz, vec2(0.07, 0.04)));
    lean += vec2(0.045, 0.02) * wind;

    vec3 pos = root;
    pos.xz += lean * bladeHeight * along * along;
    pos.xz += bladeAcross * side * width;
    pos.y += bladeHeight * along;

    vec3 tangent = vec3(2.0 * lean.x * along, 1.0, 2.0 * lean.y * along);
    bladeNormal = normalize(cross(vec3(bladeAcross.x, 0.0, bladeAcross.y), tangent));

    worldPosition = pos;
    bladeUv = vec2(float(col) / 2.0, along);
    bladeVariation = variant;

    gl_Position = params.viewProjection * vec4(pos, 1.0);
}