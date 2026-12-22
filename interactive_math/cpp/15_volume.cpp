#include "canvas.h"

const double DENSITY = 2.5;       // slider 0 12 : amount of smoke
const int STEPS = 48;             // slider 2 200 : samples along each ray
const double LAMP = 60;           // slider 0 180 : direction of the lamp: 0 = right, 90 = above, 180 = left

double hash(int x, int y, int z) {
    uint32_t h = (uint32_t)x * 73856093u ^ (uint32_t)y * 19349663u ^ (uint32_t)z * 83492791u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return (h ^ (h >> 16)) / 4294967296.0;
}
double noise(Vec3 p) {
    int i = (int)std::floor(p.x), j = (int)std::floor(p.y), k = (int)std::floor(p.z);
    double a = p.x - i, b = p.y - j, c = p.z - k, sum = 0;
    a = a * a * (3 - 2 * a); b = b * b * (3 - 2 * b); c = c * c * (3 - 2 * c);
    for (int q = 0; q < 8; q++) sum += hash(i + (q & 1), j + (q >> 1 & 1), k + (q >> 2)) * (q & 1 ? a : 1 - a) * (q & 2 ? b : 1 - b) * (q & 4 ? c : 1 - c);
    return sum;
}
double smoke(Vec3 p) {                                    // a round cloud with a rough surface
    double r = length(p);
    if (r > 1.35) return 0;
    return DENSITY * clamp01(2.2 * (1.0 - r) + 1.8 * (0.6 * noise(p * 3) + 0.4 * noise(p * 7) - 0.5));
}

int main() {
    Canvas img(160, 96);
    Vec3 light{std::cos(LAMP * PI / 180), std::sin(LAMP * PI / 180), 0.35};
    light = normalize(light);
    double middle = 0;
    for (int y = 0; y < img.h; y++)
        for (int x = 0; x < img.w; x++) {
            Vec3 o{0, 0, 4}, d = normalize({(x + 0.5 - 80) / 125, (48 - y - 0.5) / 125, -1});
            bool tile = (int)std::floor(x / 10.0) % 2 == (y / 10) % 2;
            Vec3 back = tile ? Vec3{0.10, 0.14, 0.26} : Vec3{0.05, 0.07, 0.15}, glow;
            double open = 1, near = 2.6, step = 2.8 / STEPS;   // open = share of the light that still comes through
            for (int i = 0; i < STEPS && open > 0.005; i++) {
                Vec3 p = o + d * (near + (i + 0.5) * step);
                double s = smoke(p);
                if (s <= 0) continue;
                double shade = 0;                          // a second walk, to the lamp: how much smoke is on the way?
                for (int k = 0; k < 6; k++) shade += smoke(p + light * ((k + 0.5) * 0.2)) * 0.2;
                double stopped = 1 - std::exp(-s * step);  // Beer-Lambert: equal layers take equal shares
                glow = glow + (Vec3{1, 0.85, 0.65} * (1.5 * std::exp(-shade)) + Vec3{0.12, 0.16, 0.25}) * (open * stopped);
                open *= 1 - stopped;
            }
            if (x == 80 && y == 48) middle = open;
            img.at(x, y) = glow + back * open;
        }
    img.show();
    std::printf("%.1f %% of the background light passes the middle of the cloud\n", 100 * middle);
    double through = 1;
    for (int i = 0; i < STEPS; i++) through *= std::exp(-2.0 * 1.5 / STEPS);
    check("smoke of density 2 over 1.5 m lets through", through, std::exp(-3.0), 1e-12);
}
