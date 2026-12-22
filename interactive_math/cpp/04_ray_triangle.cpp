#include "canvas.h"

const double TIP_X = 0.0;       // slider -1.5 1.5 : move the top corner left and right
const double TIP_DEPTH = 0.0;   // slider -2 2 : push the top corner away or pull it near
const int VIEW = 0;             // slider 0 1 : 0 = barycentric colors, 1 = depth

struct Hit { double t, u, v; bool yes; };

// o + t d = (1-u-v) A + u B + v C. Three equations, three unknowns: Cramer's rule with cross products.
Hit intersect(Vec3 o, Vec3 d, Vec3 A, Vec3 B, Vec3 C) {
    Vec3 e1 = B - A, e2 = C - A, p = cross(d, e2);
    double det = dot(e1, p);
    if (std::fabs(det) < 1e-12) return {0, 0, 0, false};   // the ray runs along the plane
    Vec3 s = o - A, q = cross(s, e1);
    double u = dot(s, p) / det, v = dot(d, q) / det, t = dot(e2, q) / det;
    return {t, u, v, t > 0 && u >= 0 && v >= 0 && u + v <= 1};
}

int main() {
    Canvas img(160, 96);
    Vec3 A{-1.6, -1, -4}, B{1.6, -1, -4}, C{TIP_X, 1.2, -4 - TIP_DEPTH};
    long hits = 0;
    double near = 1e9, far = 0;
    std::vector<Hit> all;
    for (int y = 0; y < img.h; y++)
        for (int x = 0; x < img.w; x++) {
            Vec3 d{(x + 0.5 - 80) / 110, (48 - y - 0.5) / 110, -1};
            all.push_back(intersect({0, 0, 0}, d, A, B, C));
            if (all.back().yes) { hits++; near = std::min(near, all.back().t); far = std::max(far, all.back().t); }
        }
    for (size_t i = 0; i < all.size(); i++) {
        Hit h = all[i];
        double shade = far - near < 1e-9 ? 1 : 1 - 0.95 * (h.t - near) / (far - near);
        img.pixels[i] = !h.yes ? Vec3{0.015, 0.015, 0.02} : VIEW == 1 ? Vec3{shade, shade, shade} : Vec3{1 - h.u - h.v, h.u, h.v};
    }
    img.show();
    std::printf("%ld of %d rays hit, depth %.2f to %.2f m\n", hits, img.w * img.h, near, far);
    Vec3 middle = (A + B + C) * (1.0 / 3);
    Hit h = intersect({0, 0, 0}, middle, A, B, C);
    check("a ray to the middle has u", h.u, 1.0 / 3, 1e-9);
    check("and t", h.t, 1, 1e-9);
}
