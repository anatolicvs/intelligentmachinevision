// A small picture and vector library for the C++ labs of this book (Apache-2.0).
// The page of the lab reads the line "@image ..." of show() and draws it. With -DPPM show() writes picture.ppm too.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

const double PI = 3.14159265358979323846;

struct Vec3 {
    double x = 0, y = 0, z = 0;
    Vec3 operator+(Vec3 b) const { return {x + b.x, y + b.y, z + b.z}; }
    Vec3 operator-(Vec3 b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3 operator*(Vec3 b) const { return {x * b.x, y * b.y, z * b.z}; }   // color times color
    Vec3 operator-() const { return {-x, -y, -z}; }
};
inline double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline double length(Vec3 a) { return std::sqrt(dot(a, a)); }
inline Vec3 normalize(Vec3 a) { return a * (1 / length(a)); }
inline double clamp01(double v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
inline Vec3 mix(Vec3 a, Vec3 b, double t) { return a * (1 - t) + b * t; }

// The sRGB curve: from linear light (0..1) to the value that a file stores (0..1).
inline double srgb(double v) { v = clamp01(v); return v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1 / 2.4) - 0.055; }

// Prints one line. The tests of the book fail if a line says WRONG.
inline void check(const char* what, double value, double expected, double tolerance) {
    std::printf("check %s: %.6g, expected %.6g, %s\n", what, value, expected, std::fabs(value - expected) <= tolerance ? "ok" : "WRONG");
}

struct Canvas {
    int w, h;
    std::vector<Vec3> pixels;   // linear light, 0 = black, 1 = white
    Canvas(int width, int height) : w(width), h(height), pixels(width * height) {}
    Vec3& at(int x, int y) { return pixels[y * w + x]; }
    void set(int x, int y, Vec3 c) { if (x >= 0 && y >= 0 && x < w && y < h) at(x, y) = c; }
    void line(double x0, double y0, double x1, double y1, Vec3 c) {
        int n = 1 + (int)std::ceil(std::min(5000.0, std::max(std::fabs(x1 - x0), std::fabs(y1 - y0))));
        for (int i = 0; i <= n; i++) set((int)std::lround(x0 + (x1 - x0) * i / n), (int)std::lround(y0 + (y1 - y0) * i / n), c);
    }
    // gamma = false stores the numbers as they are, without the sRGB curve.
    void show(bool gamma = true) const {
        std::vector<double> rgb;
        for (Vec3 c : pixels) for (double v : {c.x, c.y, c.z}) rgb.push_back(255 * (gamma ? srgb(v) : clamp01(v)));
#ifdef PPM
        if (FILE* f = std::fopen("picture.ppm", "wb")) {
            std::fprintf(f, "P6 %d %d 255\n", w, h);
            for (double v : rgb) std::fputc((int)std::lround(v), f);
            std::fclose(f);
        }
#endif
        // Brightness for each pixel, color for each block of 2 x 2 pixels (as in JPEG): 160 x 96 pixels fit in 32 KB.
        std::vector<uint8_t> out;
        auto byte = [&](double v) { out.push_back((uint8_t)std::lround(std::min(255.0, std::max(0.0, v)))); };
        auto luma = [&](int i) { return 0.299 * rgb[3 * i] + 0.587 * rgb[3 * i + 1] + 0.114 * rgb[3 * i + 2]; };
        for (int i = 0; i < w * h; i++) byte(luma(i));
        for (int k : {2, 0})
            for (int y = 0; y < h; y += 2)
                for (int x = 0; x < w; x += 2) {
                    double sum = 0, n = 0;
                    for (int v = y; v < std::min(y + 2, h); v++)
                        for (int u = x; u < std::min(x + 2, w); u++, n++) sum += rgb[3 * (v * w + u) + k] - luma(v * w + u);
                    byte(128 + sum / n * (k == 2 ? 0.564 : 0.713));
                }
        const char* code = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string text;
        while (out.size() % 3) out.push_back(0);
        for (size_t i = 0; i < out.size(); i += 3) {
            int b = out[i] << 16 | out[i + 1] << 8 | out[i + 2];
            for (int s : {18, 12, 6, 0}) text += code[b >> s & 63];
        }
        std::printf("@image %d %d %s\n", w, h, text.c_str());
    }
};
