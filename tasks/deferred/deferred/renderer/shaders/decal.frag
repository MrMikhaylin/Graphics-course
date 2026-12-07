#version 450
#extension GL_GOOGLE_include_directive : require

#define SKY_PASS
#include "params.glsl"
#include "oct.glsl"

layout(set = 0, binding = 1) uniform sampler2D gDepth;
layout(set = 0, binding = 2) uniform sampler2D decalAlbedo;
layout(set = 0, binding = 3) uniform sampler2D decalNormal;
layout(set = 0, binding = 4) uniform sampler2D decalRoughness;

layout(push_constant) uniform DecalParams
{
    mat4 localFromWorld;
    vec4 tintOpacity;
    vec4 roughNormal;
} decal;

layout(location = 0) out vec4 gAlbedo;
layout(location = 1) out vec4 gNormal;
layout(location = 2) out vec4 gMaterial;

void main()
{
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    float depth = texelFetch(gDepth, pixel, 0).r;
    if (depth >= 1.0)
        discard;

    vec2 clipPosition = (vec2(pixel) + 0.5) *
        (2.0 / vec2(textureSize(gDepth, 0))) - 1.0;
    vec4 homogeneousPosition = params.inverseViewProjection *
        vec4(clipPosition, depth, 1.0);
    vec3 worldPosition = homogeneousPosition.xyz / homogeneousPosition.w;
    vec3 localPosition = (decal.localFromWorld * vec4(worldPosition, 1.0)).xyz;
    if (any(greaterThan(abs(localPosition), vec3(1.0))))
        discard;

    vec2 uv = localPosition.xz * 0.5 + 0.5;
    vec4 albedoSample = texture(decalAlbedo, uv);
    vec3 normalSample = texture(decalNormal, uv).rgb * 2.0 - 1.0;
    vec3 localNormal = normalize(vec3(normalSample.x, normalSample.z, normalSample.y));
    vec3 worldNormal = normalize(transpose(mat3(decal.localFromWorld)) * localNormal);
    float roughness = texture(decalRoughness, uv).r;
    roughness = clamp(mix(roughness, decal.roughNormal.x, 0.5), 0.28, 1.0);

    float edgeFade = smoothstep(0.0, 0.12, 1.0 - abs(localPosition.x)) *
        smoothstep(0.0, 0.12, 1.0 - abs(localPosition.z));
    float opacity = clamp(albedoSample.a * decal.tintOpacity.a *
        params.deferredParams.y * edgeFade, 0.0, 1.0);
    float materialInfluence = clamp(params.deferredParams.z, 0.0, 1.0);
    gAlbedo = vec4(albedoSample.rgb * decal.tintOpacity.rgb, opacity);
    gNormal = params.deferredParams.x > 0.5 ?
        vec4(encodeOct(worldNormal), 0.0, opacity * materialInfluence * decal.roughNormal.y) :
        vec4(worldNormal * 0.5 + 0.5, opacity * materialInfluence * decal.roughNormal.y);
    gMaterial = vec4(roughness, 0.0, 1.0, opacity * materialInfluence);
}
