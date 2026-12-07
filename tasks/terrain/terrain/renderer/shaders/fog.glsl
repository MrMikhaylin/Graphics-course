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

vec3 applyAtmosphere(vec3 color, vec3 direction, float distanceToSurface)
{
    const int STEP_COUNT = 20;
    float worldSize = params.cameraWorldSize.w;
    float seaHeight = params.terrainParams.y * params.terrainParams.x;
    float fogHeight = max(params.fogSettings.x, 1.0);
    float patchiness = clamp(params.fogSettings.y, 0.0, 1.0);
    float transmittance = 1.0;
    vec3 scattering = vec3(0.0);
    vec3 drift = vec3(params.renderParams.x * 0.004, 0.0, params.renderParams.x * 0.002);

    for (int stepIndex = 0; stepIndex < STEP_COUNT; ++stepIndex)
    {
        float start = float(stepIndex) / float(STEP_COUNT);
        float end = float(stepIndex + 1) / float(STEP_COUNT);
        float stepLength = distanceToSurface * (end * end - start * start);
        vec3 point = params.cameraWorldSize.xyz +
            direction * distanceToSurface * (start * start + end * end) * 0.5;
        float cloud = atmosphericNoise(point * vec3(0.022, 0.045, 0.022) + drift);
        float cloudShape = smoothstep(0.3, 0.75, cloud);
        float patches = mix(1.0, 0.04 + 4.0 * cloudShape * cloudShape, patchiness);
        float layerHeight = max(
            point.y - seaHeight - (cloud - 0.5) * 26.0 * patchiness, 0.0);
        float density = 0.015 + exp(-layerHeight / fogHeight) * patches;
        float segmentTransmission = exp(
            -density * params.fogColorDensity.w * stepLength / worldSize);
        vec3 scatteredLight = params.fogColorDensity.rgb *
            (0.55 + 0.5 * cloud * patchiness + 0.04 * max(direction.y, 0.0));
        scattering += transmittance * (1.0 - segmentTransmission) * scatteredLight;
        transmittance *= segmentTransmission;
    }

    return color * transmittance + scattering;
}

vec3 atmosphericOutput(vec3 color)
{
    color = max(color, vec3(0.0)) * max(params.renderParams.z, 0.0);
    color = color / (color + 1.0);

    if (params.renderParams.y < 0.5)
    {
        color = mix(
            color * 12.92,
            1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055,
            step(vec3(0.0031308), color));
    }

    return color;
}
