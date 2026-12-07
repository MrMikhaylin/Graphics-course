float atmosphericHash(vec3 point)
{
    point = fract(point * 0.1031);
    point += dot(point, point.yzx + 33.33);
    return fract((point.x + point.y) * point.z);
}

float atmosphericNoise(vec3 point)
{
    vec3 cell = floor(point);
    vec3 offset = fract(point);
    vec3 blend = offset * offset * (3.0 - 2.0 * offset);
    return mix(
        mix(
            mix(atmosphericHash(cell), atmosphericHash(cell + vec3(1.0, 0.0, 0.0)), blend.x),
            mix(atmosphericHash(cell + vec3(0.0, 1.0, 0.0)),
                atmosphericHash(cell + vec3(1.0, 1.0, 0.0)), blend.x),
            blend.y),
        mix(
            mix(atmosphericHash(cell + vec3(0.0, 0.0, 1.0)),
                atmosphericHash(cell + vec3(1.0, 0.0, 1.0)), blend.x),
            mix(atmosphericHash(cell + vec3(0.0, 1.0, 1.0)),
                atmosphericHash(cell + vec3(1.0, 1.0, 1.0)), blend.x),
            blend.y),
        blend.z);
}
