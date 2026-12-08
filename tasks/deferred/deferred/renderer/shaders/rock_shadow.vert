#version 450
#extension GL_GOOGLE_include_directive : require

#include "params.glsl"

layout(location = 0) out vec3 worldPosition;
layout(location = 1) flat out vec3 faceNormal;

const vec3 ROCK_VERTICES[12] = vec3[12](
    vec3(-1.0, 1.618034, 0.0), vec3(1.0, 1.618034, 0.0),
    vec3(-1.0, -1.618034, 0.0), vec3(1.0, -1.618034, 0.0),
    vec3(0.0, -1.0, 1.618034), vec3(0.0, 1.0, 1.618034),
    vec3(0.0, -1.0, -1.618034), vec3(0.0, 1.0, -1.618034),
    vec3(1.618034, 0.0, -1.0), vec3(1.618034, 0.0, 1.0),
    vec3(-1.618034, 0.0, -1.0), vec3(-1.618034, 0.0, 1.0));

const ivec3 ROCK_FACES[20] = ivec3[20](
    ivec3(0, 11, 5), ivec3(0, 5, 1), ivec3(0, 1, 7),
    ivec3(0, 7, 10), ivec3(0, 10, 11), ivec3(1, 5, 9),
    ivec3(5, 11, 4), ivec3(11, 10, 2), ivec3(10, 7, 6),
    ivec3(7, 1, 8), ivec3(3, 9, 4), ivec3(3, 4, 2),
    ivec3(3, 2, 6), ivec3(3, 6, 8), ivec3(3, 8, 9),
    ivec3(4, 9, 5), ivec3(2, 4, 11), ivec3(6, 2, 10),
    ivec3(8, 6, 7), ivec3(9, 8, 1));

float rockHash(vec2 value)
{
    vec3 point = fract(vec3(value.xyx) * 0.1031);
    point += dot(point, point.yzx + 33.33);
    return fract((point.x + point.y) * point.z);
}

vec3 rockVertex(vec3 vertex, vec2 cell, vec3 size)
{
    float variation = mix(0.9, 1.1, rockHash(cell + vertex.xy * 7.1 + vertex.z * 13.9));
    return vertex * size * variation;
}

vec3 rotateRock(vec3 point, vec2 direction)
{
    return vec3(
        point.x * direction.x - point.z * direction.y,
        point.y,
        point.x * direction.y + point.z * direction.x);
}

float groundHeight(vec2 position)
{
    return textureLod(terrainHeight, position / params.cameraWorldSize.w + 0.5, 0.0).r;
}

vec2 shorePosition(float side, float z, float height)
{
    float localZ = z * 2.0 / params.cameraWorldSize.w;
    float valleyCenter = (0.1 * sin(localZ * 3.7) +
        0.025 * sin(localZ * 9.0) + 0.015) * params.cameraWorldSize.w * 0.5;
    float inner = valleyCenter;
    float outer = inner;
    for (int step = 1; step <= 10; ++step)
    {
        outer = valleyCenter + side * float(step) * params.cameraWorldSize.w * 0.025;
        if (groundHeight(vec2(outer, z)) >= height)
            break;
        inner = outer;
    }
    for (int step = 0; step < 7; ++step)
    {
        float middle = (inner + outer) * 0.5;
        if (groundHeight(vec2(middle, z)) < height)
            inner = middle;
        else
            outer = middle;
    }
    return vec2((inner + outer) * 0.5, z);
}

void main()
{
    const vec3 groups[10] = vec3[10](
        vec3(1.0, 75.0, 1.35), vec3(1.0, 87.0, 0.65),
        vec3(1.0, 5.0, 1.2),
        vec3(1.0, -27.0, 1.0), vec3(1.0, -55.0, 1.1),
        vec3(-1.0, 76.0, 0.9), vec3(-1.0, 55.0, 2.0),
        vec3(-1.0, 18.0, 1.1), vec3(-1.0, -19.0, 1.1),
        vec3(-1.0, -43.0, 0.75));
    int groupIndex = gl_InstanceIndex / 8;
    int member = gl_InstanceIndex % 8;
    vec2 cell = vec2(groupIndex, member);
    vec3 group = groups[groupIndex];
    float worldScale = params.cameraWorldSize.w / 320.0;
    float groupRadius = group.z * worldScale;
    float targetHeight = params.terrainParams.y +
        mix(0.032, 0.043, rockHash(vec2(groupIndex, 23.0)));
    vec2 center = shorePosition(group.x, group.y * worldScale, targetHeight);
    if (member != 0)
    {
        float orbit = (float(member) / 7.0 + rockHash(cell + 17.0) * 0.22) * 6.2831853;
        float spread = groupRadius * mix(1.0, 2.2, rockHash(cell + 37.0));
        center += vec2(cos(orbit) * 0.7, sin(orbit)) * spread;
    }
    vec2 terrainUv = center / params.cameraWorldSize.w + 0.5;
    float height = groundHeight(center);
    bool visible = height > params.terrainParams.y - 0.018 &&
        height < params.terrainParams.y + 0.08 &&
        (member == 0 || rockHash(cell + 73.0) > 0.18) &&
        distance(center, vec2(42.0, 95.0) * worldScale) > 9.0 * worldScale &&
        all(greaterThan(terrainUv, vec2(0.03))) &&
        all(lessThan(terrainUv, vec2(0.97)));

    worldPosition = vec3(0.0);
    faceNormal = vec3(0.0, 1.0, 0.0);
    if (!visible)
    {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        return;
    }

    float radius = groupRadius;
    if (member != 0)
        radius *= mix(0.2, 0.52, rockHash(cell + 89.0));
    vec3 size = radius * vec3(
        mix(1.05, 1.4, rockHash(cell + 107.0)),
        mix(0.4, 0.65, rockHash(cell + 131.0)),
        mix(0.75, 1.2, rockHash(cell + 149.0)));
    float angle = rockHash(cell + 167.0) * 6.2831853;
    vec2 direction = vec2(cos(angle), sin(angle));
    ivec3 face = ROCK_FACES[gl_VertexIndex / 12];
    vec3 a = normalize(ROCK_VERTICES[face.x]);
    vec3 b = normalize(ROCK_VERTICES[face.y]);
    vec3 c = normalize(ROCK_VERTICES[face.z]);
    vec3 vertices[6] = vec3[6](a, b, c,
        normalize(a + b), normalize(b + c), normalize(c + a));
    const ivec3 subfaces[4] = ivec3[4](
        ivec3(0, 3, 5), ivec3(3, 1, 4), ivec3(5, 4, 2), ivec3(3, 4, 5));
    ivec3 subface = subfaces[(gl_VertexIndex % 12) / 3];
    vec3 first = rockVertex(vertices[subface.x], cell, size);
    vec3 second = rockVertex(vertices[subface.y], cell, size);
    vec3 third = rockVertex(vertices[subface.z], cell, size);
    vec3 normal = cross(second - first, third - first);
    normal *= dot(normal, first + second + third) >= 0.0 ? 1.0 : -1.0;
    faceNormal = normalize(rotateRock(normal, direction));

    vec3 triangle[3] = vec3[3](first, second, third);
    vec3 localPosition = triangle[gl_VertexIndex % 3];
    vec2 across = vec2(-direction.y, direction.x);
    float supportHeight = min(height, min(
        min(groundHeight(center + direction * size.x * 0.65),
            groundHeight(center - direction * size.x * 0.65)),
        min(groundHeight(center + across * size.z * 0.65),
            groundHeight(center - across * size.z * 0.65))));
    float baseHeight = mix(height, supportHeight, 0.4) * params.terrainParams.x;
    worldPosition = vec3(center.x, baseHeight, center.y) + rotateRock(localPosition, direction);
    gl_Position = params.lightViewProjection * vec4(worldPosition, 1.0);
}