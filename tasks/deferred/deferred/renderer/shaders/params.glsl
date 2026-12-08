layout(set = 0, binding = 0, std140) uniform Params
{
    mat4 viewProjection;
    mat4 lightViewProjection;
    vec4 cameraWorldSize;
    vec4 terrainParams;
    vec4 materialHeights;
    vec4 sunDirectionIntensity;
    vec4 sunColorAmbient;
    vec4 fogColorDensity;
    vec4 fogSettings;
    mat4 inverseViewProjection;
    vec4 renderParams;
    vec4 deferredParams;
    vec4 shadowParams;
    vec4 grassParams;
} params;

#ifndef SKY_PASS
layout(set = 0, binding = 1) uniform sampler2D terrainHeight;
#if !defined(GRASS_PASS) && !defined(WATER_PASS)
layout(set = 0, binding = 2) uniform sampler2DArray materialAlbedo;
layout(set = 0, binding = 3) uniform sampler2DArray materialRoughness;
layout(set = 0, binding = 4) uniform sampler2DArray materialHeight;
#endif
#endif