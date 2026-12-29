#include "canvas.h"

const int SAMPLES = 4;           // slider 1 256 : random points on the lamp for each pixel
const double LAMP_SIZE = 2;      // slider 0.05 5 : width of the lamp in m
const bool GRID = false;         // slider 0 1 : 1 = one random point in each cell of a grid on the lamp

int main() {
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> u(0, 1);
    Canvas img(160, 96);
    const Vec3 ball{0, 0.7, 0};                           // a ball of radius 0.7 m on the floor, the lamp hangs at 4 m
    auto visible = [&](Vec3 p, double a, double b) {
        Vec3 l = Vec3{(a - 0.5) * LAMP_SIZE - 1.2, 4, (b - 0.5) * LAMP_SIZE} - p, oc = p - ball;
        double t = std::sqrt(dot(l, l)), half = dot(oc, l * (1 / t)), disc = half * half - dot(oc, oc) + 0.49;
        return !(disc > 0 && -half - std::sqrt(disc) > 1e-6);
    };
    int cells = std::max(1, (int)std::sqrt(SAMPLES));
    auto light = [&](Vec3 p, bool grid) {                 // the visible share of the lamp: the mean of yes and no answers
        int n = grid ? cells * cells : SAMPLES, seen = 0;
        for (int i = 0; i < n; i++)
            seen += grid ? visible(p, (i % cells + u(rng)) / cells, (i / cells + u(rng)) / cells) : visible(p, u(rng), u(rng));
        return (double)seen / n;
    };
    for (int y = 0; y < img.h; y++)
        for (int x = 0; x < img.w; x++) {
            Vec3 o{0, 3.2, 5}, d = normalize({(x + 0.5 - 80) / 150, (45 - y - 0.5) / 150 - 0.5, -1}), oc = o - ball;
            double half = dot(oc, d), disc = half * half - dot(oc, oc) + 0.49;
            if (disc > 0) {
                Vec3 p = o + d * (-half - std::sqrt(disc)), n = normalize(p - ball);
                img.at(x, y) = Vec3{0.9, 0.13, 0.08} * (0.08 + 0.92 * std::max(0.0, dot(n, normalize(Vec3{-1.2, 4, 0} - p))));
            } else {
                Vec3 p = o + d * (-o.y / d.y);
                img.at(x, y) = Vec3{0.8, 0.75, 0.65} * (0.05 + 0.95 * light(p, GRID) * 16 / (dot(p, p) + 16));
            }
        }
    img.show();
    // Measure the noise at one point in the half shadow: repeat the estimate 4000 times.
    Vec3 p{1.0, 0, 0};
    double exact = 0;
    for (int i = 0; i < 400 * 400; i++) exact += visible(p, (i % 400 + 0.5) / 400, (i / 400 + 0.5) / 400) / 160000.0;
    double error = 0;
    for (int i = 0; i < 4000; i++) { double e = light(p, false) - exact; error += e * e / 4000; }
    std::printf("visible share of the lamp %.3f, noise of one pixel %.4f\n", exact, std::sqrt(error));
    check("noise times the square root of the samples", std::sqrt(error * SAMPLES), std::sqrt(exact * (1 - exact)), 0.05);
}
