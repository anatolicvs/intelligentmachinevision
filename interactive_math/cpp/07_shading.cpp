#include "canvas.h"

const double LAMP_X = -2.5;      // slider -5 5 : position of the lamp
const double LAMP_HEIGHT = 2.5;  // slider 0.6 6 : height of the lamp
const double SHINE = 40;         // slider 1 400 : small = broad highlight, large = sharp highlight
const double GLOSS = 0.4;        // slider 0 1 : share of the light in the highlight

struct Ball { Vec3 center, color; };

int main() {
    const std::vector<Ball> balls = {{{-1.7, 0, -6}, {0.9, 0.13, 0.08}}, {{0.45, 0, -6}, {0.95, 0.62, 0.1}}, {{2.6, 0, -6}, {0.12, 0.35, 0.85}}};
    Canvas img(160, 96);
    Vec3 lamp{LAMP_X, LAMP_HEIGHT, -4};
    double power = 9;
    for (int y = 0; y < img.h; y++)
        for (int x = 0; x < img.w; x++) {
            Vec3 d = normalize({(x + 0.5 - 70) / 125, (42 - y - 0.5) / 125, -1}), p, n, color;
            double best = d.y < 0 ? -1 / d.y : 1e9;              // the floor lies 1 m below the camera
            if (best < 30) { p = d * best; n = {0, 1, 0}; color = {0.35, 0.33, 0.3}; }
            for (const Ball& b : balls) {
                double half = dot(d, b.center), disc = half * half - dot(b.center, b.center) + 1;
                if (disc > 0 && half - std::sqrt(disc) < best) {
                    best = half - std::sqrt(disc);
                    p = d * best; n = normalize(p - b.center); color = b.color;
                }
            }
            if (best >= 30) { img.at(x, y) = {0.02, 0.02, 0.03}; continue; }
            Vec3 l = lamp - p;
            double r2 = dot(l, l);
            l = normalize(l);
            // Lambert: a tilted surface gets less light, by the cosine. A point lamp loses strength with 1 / r^2.
            double light = power / r2 * std::max(0.0, dot(n, l));
            bool floor = n.y == 1;
            for (const Ball& b : balls) {                       // is a ball between the point and the lamp?
                Vec3 oc = p + n * 1e-3 - b.center;
                double half = dot(oc, l), disc = half * half - dot(oc, oc) + 1;
                if (disc > 0 && -half - std::sqrt(disc) > 0 && -half - std::sqrt(disc) < std::sqrt(r2)) light = 0;
            }
            // Phong: the highlight is bright where the mirrored lamp direction points to the eye.
            Vec3 mirror = n * (2 * dot(n, l)) - l;
            double spot = floor ? 0 : std::pow(std::max(0.0, dot(mirror, -d)), SHINE) * (SHINE + 2) / 8;
            img.at(x, y) = color * (0.02 + (1 - GLOSS) * light) + Vec3{1, 1, 1} * (GLOSS * light * spot);
        }
    img.show();
    double sum = 0;                                             // the cosine over the half sphere sums to pi
    int N = 2000;
    for (int i = 0; i < N; i++) { double a = (i + 0.5) * PI / 2 / N; sum += std::cos(a) * std::sin(a) * 2 * PI * PI / 2 / N; }
    check("integral of the cosine over the half sphere", sum, PI, 1e-5);
}
