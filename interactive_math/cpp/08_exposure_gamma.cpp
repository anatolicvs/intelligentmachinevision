#include "canvas.h"

const double STOPS = 0;          // slider -5 5 : exposure in stops, +1 stop = twice the light
const bool GAMMA = true;         // slider 0 1 : 1 = store with the sRGB curve, 0 = store the light itself
const int BITS = 8;              // slider 2 8 : bits for each stored value

int main() {
    Canvas img(160, 96);
    double exposure = std::pow(2, STOPS);
    int clipped = 0;
    for (int y = 0; y < img.h; y++)
        for (int x = 0; x < img.w; x++) {
            Vec3 light;
            if (y < 32) light = Vec3{1, 1, 1} * ((double)x / (img.w - 1));                       // top: light grows in equal steps
            else if (y < 64) light = Vec3{1, 1, 1} * std::pow(2, 10.0 * x / (img.w - 1) - 10);   // middle: each 16 pixels double the light
            else {                                                                              // bottom: a dim room with a bright window
                double window = x > 100 && x < 142 && y > 69 && y < 91 ? 3.0 : 0.0;
                double lamp = 0.25 / (1 + (std::pow(x - 35.0, 2) + std::pow(y - 80.0, 2)) / 150);
                light = Vec3{0.05, 0.035, 0.02} + Vec3{1, 0.7, 0.4} * lamp + Vec3{0.75, 0.9, 1} * window;
            }
            light = light * exposure;
            clipped += std::max({light.x, light.y, light.z}) > 1;
            double levels = (1 << BITS) - 1;
            auto store = [&](double v) { return std::round((GAMMA ? srgb(v) : clamp01(v)) * levels) / levels; };
            img.at(x, y) = {store(light.x), store(light.y), store(light.z)};
        }
    img.show(false);                                    // the curve is in the numbers already
    std::printf("%.1f %% of the pixels are too bright: their detail is lost\n", 100.0 * clipped / (img.w * img.h));
    int dark = 0, dark_linear = 0;                      // how many of 256 codes describe the darkest tenth of the light?
    for (int i = 0; i < 256; i++) { double v = i / 255.0; dark_linear += v <= 0.1; dark += v <= srgb(0.1); }
    std::printf("codes for the darkest tenth of the light: %d with the curve, %d without\n", dark, dark_linear);
    check("half the light is stored as", std::round(255 * srgb(0.5)), 188, 0);
}
