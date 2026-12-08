const float LUMINANCE_FLOOR = 0.00001;

float luminance(vec3 color)
{
    return dot(color, vec3(0.2126, 0.7152, 0.0722));
}
