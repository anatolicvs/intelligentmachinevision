#include "canvas.h"

const double SUN_HEIGHT = 8;      // slider -4 80 : height of the sun above the horizon, in degrees
const double HAZE = 1.0;          // slider 0 10 : dust and water drops in the air; 0 = clean air
const double AIR = 1.0;           // slider 0 5 : amount of air; 1 = Earth
const double EXPOSURE = 14;       // slider 2 60 : brightness of the picture

const double GROUND = 6360e3, TOP = 6420e3;                    // radius of the Earth and of the air, in m
const Vec3 RAYLEIGH{5.8e-6, 13.5e-6, 33.1e-6};                 // air scatters blue light most: 1 / wavelength^4
const double MIE = 21e-6;                                      // haze scatters all colors alike

double leave(Vec3 o, Vec3 d, double radius) {                  // distance to the sphere around the center of the Earth
    double half = dot(o, d), disc = half * half - dot(o, o) + radius * radius;
    return disc < 0 ? -1 : -half + std::sqrt(disc);
}

Vec3 sky(Vec3 d, Vec3 sun) {
    Vec3 o{0, GROUND + 2, 0}, air, haze;
    const int N = 24, M = 8;
    double step = leave(o, d, TOP) / N, seen_air = 0, seen_haze = 0;
    for (int i = 0; i < N; i++) {
        Vec3 p = o + d * ((i + 0.5) * step);
        double h = length(p) - GROUND, a = AIR * std::exp(-h / 8000) * step, b = HAZE * std::exp(-h / 1200) * step;
        seen_air += a;
        seen_haze += b;
        double way = leave(p, sun, TOP) / M, light_air = 0, light_haze = 0;
        bool night = false;
        for (int j = 0; j < M; j++) {
            double k = length(p + sun * ((j + 0.5) * way)) - GROUND;
            if (k < 0) { night = true; break; }                // the Earth stands between the point and the sun
            light_air += AIR * std::exp(-k / 8000) * way;
            light_haze += HAZE * std::exp(-k / 1200) * way;
        }
        if (night) continue;
        Vec3 depth = RAYLEIGH * (seen_air + light_air) + Vec3{1, 1, 1} * (1.1 * MIE * (seen_haze + light_haze));
        Vec3 left{std::exp(-depth.x), std::exp(-depth.y), std::exp(-depth.z)};
        air = air + left * a;
        haze = haze + left * b;
    }
    double c = dot(d, sun), g = 0.76;
    double phase_air = 3 / (16 * PI) * (1 + c * c);
    double phase_haze = 3 / (8 * PI) * (1 - g * g) * (1 + c * c) / ((2 + g * g) * std::pow(1 + g * g - 2 * g * c, 1.5));
    return RAYLEIGH * air * phase_air + haze * (MIE * phase_haze);
}

int main() {
    Canvas img(160, 96);
    double a = SUN_HEIGHT * PI / 180;
    Vec3 sun{0, std::sin(a), -std::cos(a)};
    for (int y = 0; y < img.h; y++)
        for (int x = 0; x < img.w; x++) {
            double up = (90 - y - 0.5) * 0.9 * PI / 180, side = (x + 0.5 - 80) * 0.9 * PI / 180;   // 0.9 degrees for each pixel
            if (up <= 0) { img.at(x, y) = {0.004, 0.004, 0.006}; continue; }
            Vec3 c = sky({std::sin(side) * std::cos(up), std::sin(up), -std::cos(side) * std::cos(up)}, sun) * EXPOSURE;
            img.at(x, y) = {1 - std::exp(-c.x), 1 - std::exp(-c.y), 1 - std::exp(-c.z)};
        }
    img.show();
    double sum = 0;                                            // no light is lost: the phase function sums to 1 over the sphere
    for (int i = 0; i < 2000; i++) { double c = -1 + (i + 0.5) / 1000; sum += 3 / (16 * PI) * (1 + c * c) * 2 * PI / 1000; }
    check("phase function over all directions", sum, 1, 1e-6);
    check("blue scatters more than red by the factor", RAYLEIGH.z / RAYLEIGH.x, std::pow(680.0 / 440.0, 4), 0.1);
}
