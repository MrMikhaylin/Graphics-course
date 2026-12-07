vec2 octSign(vec2 value)
{
    return vec2(value.x < 0.0 ? -1.0 : 1.0, value.y < 0.0 ? -1.0 : 1.0);
}

vec2 encodeOct(vec3 normal)
{
    normal /= abs(normal.x) + abs(normal.y) + abs(normal.z);
    vec2 encoded = normal.xy;
    if (normal.z < 0.0)
        encoded = (1.0 - abs(encoded.yx)) * octSign(encoded);
    return encoded * 0.5 + 0.5;
}

vec3 decodeOct(vec2 encoded)
{
    vec2 projected = encoded * 2.0 - 1.0;
    vec3 normal = vec3(projected, 1.0 - abs(projected.x) - abs(projected.y));
    if (normal.z < 0.0)
        normal.xy = (1.0 - abs(normal.yx)) * octSign(normal.xy);
    return normalize(normal);
}
