#include "luminance.glsl"
#include "statistics.glsl"

layout(push_constant) uniform AnalysisParams
{
    uint sharedMemory;
    float deltaTime;
} analysis;

vec2 logLuminanceRange()
{
    return log2(max(uintBitsToFloat(uvec2(stats.minimum, stats.maximum)), LUMINANCE_FLOOR));
}
