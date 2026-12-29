#include "canvas.h"

const double TILES = 1.0;        // slider 0.3 4 : squares for each meter of floor
const int METHOD = 0;            // slider 0 2 : 0 = nearest value, 1 = bilinear, 2 = bilinear on a smaller copy (mipmap)
const double CAMERA_HEIGHT = 1;  // slider 0.2 4 : height of the camera in m

struct Texture { int n; std::vector<double> v; double at(int x, int y) const { return v[(y & (n - 1)) * n + (x & (n - 1))]; } };

double bilinear(const Texture& t, double u, double v) {   // the four neighbors, weighted by the distance to each
    double x = u * t.n - 0.5, y = v * t.n - 0.5;
    int i = (int)std::floor(x), j = (int)std::floor(y);
    double a = x - i, b = y - j;
    return (1 - b) * ((1 - a) * t.at(i, j) + a * t.at(i + 1, j)) + b * ((1 - a) * t.at(i, j + 1) + a * t.at(i + 1, j + 1));
}

int main() {
    std::vector<Texture> level = {{64, std::vector<double>(64 * 64)}};
    for (int y = 0; y < 64; y++)
        for (int x = 0; x < 64; x++) level[0].v[y * 64 + x] = (x / 32 + y / 32) % 2 ? 0.03 : 0.85;
    while (level.back().n > 1) {                          // each copy is half as large: the mean of 2 x 2 values
        const Texture t = level.back();
        Texture half{t.n / 2, {}};
        for (int y = 0; y < half.n; y++)
            for (int x = 0; x < half.n; x++) half.v.push_back((t.at(2 * x, 2 * y) + t.at(2 * x + 1, 2 * y) + t.at(2 * x, 2 * y + 1) + t.at(2 * x + 1, 2 * y + 1)) / 4);
        level.push_back(half);
    }
    Canvas img(160, 96);
    const double f = 110, repeat = TILES / 2;             // one texture holds 2 x 2 squares
    for (int y = 0; y < img.h; y++)
        for (int x = 0; x < img.w; x++) {
            double down = (y + 0.5 - 22) / f;
            if (down <= 0) { img.at(x, y) = mix({0.7, 0.78, 0.9}, {0.2, 0.4, 0.75}, 1 - y / 22.0); continue; }
            double z = CAMERA_HEIGHT / down, u = (x + 0.5 - 80) / f * z * repeat, v = z * repeat, value;
            // One step down in the picture moves dv in the texture. Take the copy where that step is about one value.
            double step = z * z / (CAMERA_HEIGHT * f) * repeat * 64, l = std::min(6.0, std::max(0.0, std::log2(step)));
            u -= std::floor(u);
            v -= std::floor(v);
            if (METHOD == 0) value = level[0].at((int)(u * 64), (int)(v * 64));
            else if (METHOD == 1) value = bilinear(level[0], u, v);
            else { int k = std::min(5, (int)l); value = (1 - (l - k)) * bilinear(level[k], u, v) + (l - k) * bilinear(level[k + 1], u, v); }
            img.at(x, y) = Vec3{1, 0.93, 0.8} * value;
        }
    img.show();
    check("mean of the texture in the last copy", level.back().v[0], 0.44, 1e-12);
}
