const uint BIN_COUNT = 100;

#ifndef STATS_ACCESS
#define STATS_ACCESS
#endif

layout(set = 0, binding = 1, std430) STATS_ACCESS buffer Statistics
{
    uint minimum;
    uint maximum;
    uint histogram[BIN_COUNT];
    float exposure;
} stats;
