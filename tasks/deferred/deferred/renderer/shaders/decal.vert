#version 450
#extension GL_GOOGLE_include_directive : require

#define SKY_PASS
#include "params.glsl"

layout(push_constant) uniform DecalParams
{
    mat4 localFromWorld;
    vec4 tintOpacity;
    vec4 roughNormal;
} decal;

void main()
{
    const vec2 corners[6] = vec2[6](
        vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
        vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
    const vec3 faceCenters[6] = vec3[6](
        vec3(1.0, 0.0, 0.0), vec3(-1.0, 0.0, 0.0),
        vec3(0.0, 1.0, 0.0), vec3(0.0, -1.0, 0.0),
        vec3(0.0, 0.0, 1.0), vec3(0.0, 0.0, -1.0));
    const vec3 faceRight[6] = vec3[6](
        vec3(0.0, 0.0, -1.0), vec3(0.0, 0.0, 1.0),
        vec3(1.0, 0.0, 0.0), vec3(1.0, 0.0, 0.0),
        vec3(1.0, 0.0, 0.0), vec3(-1.0, 0.0, 0.0));
    const vec3 faceUp[6] = vec3[6](
        vec3(0.0, 1.0, 0.0), vec3(0.0, 1.0, 0.0),
        vec3(0.0, 0.0, -1.0), vec3(0.0, 0.0, 1.0),
        vec3(0.0, 1.0, 0.0), vec3(0.0, 1.0, 0.0));

    int face = gl_VertexIndex / 6;
    vec2 corner = corners[gl_VertexIndex % 6];
    vec3 localPosition = faceCenters[face] +
        faceRight[face] * corner.x + faceUp[face] * corner.y;
    gl_Position = params.viewProjection * inverse(decal.localFromWorld) *
        vec4(localPosition, 1.0);
}
