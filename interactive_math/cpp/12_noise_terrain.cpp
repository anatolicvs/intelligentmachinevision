#include "canvas.h"

const int OCTAVES = 5;           // slider 1 8 : layers of noise, each twice as fine
const double ROUGHNESS = 0.5;    // slider 0.2 0.8 : strength of each layer, compared with the layer before
const double SCALE = 0.45;       // slider 0.1 2 : hills for each meter
const bool PERLIN = true;        // slider 0 1 : 1 = random slopes (Perlin), 0 = random heights (value noise)
const int SEED = 11;             // slider 1 99 : another number, another landscape

uint32_t hash(int x, int y) {    // the same cell always gives the same number
    uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u + (uint32_t)SEED * 2147483647u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}
double fade(double t) { return t * t * t * (t * (6 * t - 15) + 10); }   // slope 0 at both ends: no visible seam

double noise(double x, double y) {
    int i = (int)std::floor(x), j = (int)std::floor(y);
    double a = x - i, b = y - j, corner[4];
    for (int k = 0; k < 4; k++) {
        int p = k & 1, q = k >> 1;
        double r = hash(i + p, j + q) / 4294967296.0, angle = 2 * PI * r;
        corner[k] = PERLIN ? 1.4 * (std::cos(angle) * (a - p) + std::sin(angle) * (b - q)) : 2 * r - 1;
    }
    double u = fade(a), v = fade(b);
    return (1 - v) * ((1 - u) * corner[0] + u * corner[1]) + v * ((1 - u) * corner[2] + u * corner[3]);
}

double height(double x, double z) {
    double sum = 0, strength = 1, scale = SCALE;
    for (int o = 0; o < OCTAVES; o++, strength *= ROUGHNESS, scale *= 2) sum += strength * noise(x * scale + 17 * o, z * scale);
    return 0.9 * sum;
}

int main() {
    Canvas img(160, 96);
    const Vec3 sun = normalize({-1, 0.7, -0.3});
    for (int x = 0; x < img.w; x++)
        for (int y = 0; y < img.h; y++) {
            double dx = (x + 0.5 - 80) / 110, dy = (30 - y - 0.5) / 110;
            Vec3 sky = mix({0.95, 0.75, 0.55}, {0.2, 0.4, 0.75}, clamp01(0.3 + 3 * dy)), color = sky;
            for (double t = 1; t < 24; t += 0.02 + 0.012 * t) {   // walk along the ray until it is below the ground
                double X = dx * t, Y = 1.7 + dy * t, Z = -t, h = std::max(height(X, Z), -0.35);
                if (Y > h) continue;
                Vec3 n{0, 1, 0};
                double e = 0.02 + 0.004 * t;
                if (h > -0.35) n = normalize({height(X - e, Z) - height(X + e, Z), 2 * e, height(X, Z - e) - height(X, Z + e)});
                Vec3 ground = h <= -0.35 ? Vec3{0.05, 0.16, 0.3} : h < -0.25 ? Vec3{0.6, 0.5, 0.3} : h < 0.55 ? Vec3{0.12, 0.3, 0.08} : Vec3{0.8, 0.8, 0.82};
                color = mix(ground * (0.2 + 1.0 * std::max(0.0, dot(n, sun))), sky, 1 - std::exp(-0.004 * t * t));
                break;
            }
            img.at(x, y) = color;
        }
    img.show();
    if (PERLIN) check("Perlin noise at a grid point", noise(5, -3), 0, 1e-12);
    double left = noise(2 - 1e-7, 0.3), right = noise(2 + 1e-7, 0.3);
    check("no jump at the border of a cell", left - right, 0, 1e-5);
}
