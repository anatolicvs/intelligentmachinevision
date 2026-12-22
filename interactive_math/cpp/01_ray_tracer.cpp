#include "canvas.h"

const double FIELD_OF_VIEW = 50;   // slider 20 100 : field of view in degrees
const double LIGHT_X = -4;         // slider -8 8 : position of the lamp, left to right
const double MIRROR = 0.35;        // slider 0 0.9 : share of light that the balls reflect
const int BOUNCES = 3;             // slider 0 5 : how often a ray may bounce

struct Ball { Vec3 center; double radius; Vec3 color; };
const std::vector<Ball> balls = {
    {{0, 0, -6}, 1.0, {0.9, 0.12, 0.08}}, {{-2.1, -0.3, -7}, 0.7, {0.1, 0.35, 0.8}},
    {{1.55, -0.45, -5}, 0.55, {0.95, 0.65, 0.1}}, {{0, -1001, -6}, 1000, {0.55, 0.55, 0.5}}};   // the last ball is the floor

// |o + t d - c|^2 = r^2 is a quadratic equation in t. The smaller positive root is the visible point.
double hit(Vec3 o, Vec3 d, const Ball& b) {
    Vec3 oc = o - b.center;
    double half = dot(oc, d), rest = dot(oc, oc) - b.radius * b.radius, disc = half * half - rest;
    if (disc < 0) return -1;
    double t = -half - std::sqrt(disc);
    if (t < 1e-4) t = -half + std::sqrt(disc);
    return t > 1e-4 ? t : -1;
}

int nearest(Vec3 o, Vec3 d, double& t) {
    int best = -1;
    t = 1e9;
    for (size_t i = 0; i < balls.size(); i++) {
        double s = hit(o, d, balls[i]);
        if (s > 0 && s < t) { t = s; best = (int)i; }
    }
    return best;
}

Vec3 trace(Vec3 o, Vec3 d, int depth) {
    double t;
    int i = nearest(o, d, t);
    if (i < 0) return mix({0.9, 0.9, 0.95}, {0.25, 0.45, 0.8}, clamp01(d.y * 1.5 + 0.3));   // the sky
    Vec3 p = o + d * t, n = normalize(p - balls[i].center), to_light = normalize(Vec3{LIGHT_X, 5, -2} - p);
    double shadow_t;
    bool shadow = nearest(p + n * 1e-3, to_light, shadow_t) >= 0;   // a second ray asks: does the point see the lamp?
    Vec3 color = balls[i].color * (0.12 + (shadow ? 0 : 0.88 * std::max(0.0, dot(n, to_light))));
    if (depth < BOUNCES) color = mix(color, trace(p + n * 1e-3, d - n * (2 * dot(d, n)), depth + 1), MIRROR);
    return color;
}

int main() {
    Canvas img(160, 96);
    double half = std::tan(FIELD_OF_VIEW * PI / 360);   // half the width of the picture at distance 1
    for (int y = 0; y < img.h; y++)
        for (int x = 0; x < img.w; x++)
            for (double s : {0.25, 0.75})               // two rays for each pixel make smooth edges
                img.at(x, y) = img.at(x, y) + trace({0, 0, 0}, normalize({(2 * (x + s) / img.w - 1) * half,
                                                    (1 - 2 * (y + 1 - s) / img.h) * half * img.h / img.w, -1}), 0) * 0.5;
    img.show();
    check("distance to the red ball", hit({0, 0, 0}, {0, 0, -1}, balls[0]), 5, 1e-9);
}
