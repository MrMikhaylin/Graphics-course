vec3 environmentColor(vec3 direction)
{
    float seaHeight = params.terrainParams.y * params.terrainParams.x;
    float cloudHeight = seaHeight + params.terrainParams.x * 0.7;
    float cloudDistance = max(cloudHeight - params.cameraWorldSize.y, 1.0) /
        max(direction.y, 0.035);
    vec3 cloudPoint = params.cameraWorldSize.xyz + direction * min(cloudDistance, 2200.0);
    vec3 drift = vec3(params.renderParams.x * 0.001, 0.0, params.renderParams.x * 0.0004);
    float clouds = atmosphericNoise(cloudPoint * vec3(0.0035, 0.001, 0.0035) + drift) * 0.65;
    clouds += atmosphericNoise(cloudPoint * vec3(0.011, 0.003, 0.011) + drift) * 0.25;
    clouds += atmosphericNoise(cloudPoint * vec3(0.032, 0.009, 0.032) + drift) * 0.1;
    float cloudCover = smoothstep(0.26, 0.68, clouds);
    float horizon = exp(-max(direction.y, 0.0) * 3.0);
    vec3 sky = mix(vec3(0.011, 0.015, 0.017), vec3(0.018, 0.024, 0.027), horizon);
    return sky * mix(0.6, 1.8, cloudCover);
}
