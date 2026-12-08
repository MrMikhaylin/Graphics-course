vec4 materialWeights(float height)
{
    float halfWidth = max(params.materialHeights.w * 0.5, 0.001);
    vec3 transition = smoothstep(
        params.materialHeights.xyz - halfWidth,
        params.materialHeights.xyz + halfWidth,
        vec3(height));
    float snow = transition.z;
    float rock = (1.0 - snow) * transition.y;
    float grass = (1.0 - snow) * (1.0 - transition.y) * transition.x;
    float sand = (1.0 - snow) * (1.0 - transition.y) * (1.0 - transition.x);
    return vec4(sand, grass, rock, snow);
}