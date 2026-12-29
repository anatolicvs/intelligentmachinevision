#include "canvas.h"

const double KELVIN = 3000;       // slider 1000 12000 : temperature of the lamp
const bool WHITE_BALANCE = false; // slider 0 1 : 1 = the camera divides by the color of the lamp

// Planck's law: the light of a hot body at one wavelength (in m).
double planck(double wavelength, double T) {
    const double h = 6.62607015e-34, c = 299792458, k = 1.380649e-23;
    return 2 * h * c * c / (std::pow(wavelength, 5) * std::expm1(h * c / (wavelength * k * T)));
}

// The three curves of the eye as sums of bell curves (Wyman, Sloan and Shirley, JCGT 2013), then XYZ to sRGB light.
double bell(double x, double m, double left, double right) { double t = (x - m) / (x < m ? left : right); return std::exp(-0.5 * t * t); }
Vec3 color_of(double T) {
    double X = 0, Y = 0, Z = 0;
    for (double w = 380; w <= 780; w += 5) {
        double e = planck(w * 1e-9, T);
        X += e * (1.056 * bell(w, 599.8, 37.9, 31.0) + 0.362 * bell(w, 442.0, 16.0, 26.7) - 0.065 * bell(w, 501.1, 20.4, 26.2));
        Y += e * (0.821 * bell(w, 568.8, 46.9, 40.5) + 0.286 * bell(w, 530.9, 16.3, 31.1));
        Z += e * (1.217 * bell(w, 437.0, 11.8, 36.0) + 0.681 * bell(w, 459.0, 26.0, 13.8));
    }
    Vec3 c{3.2406 * X - 1.5372 * Y - 0.4986 * Z, -0.9689 * X + 1.8758 * Y + 0.0415 * Z, 0.0557 * X - 0.2040 * Y + 1.0570 * Z};
    c = {std::max(0.0, c.x), std::max(0.0, c.y), std::max(0.0, c.z)};
    return c * (1 / std::max({c.x, c.y, c.z}));
}

int main() {
    Canvas img(160, 96);
    Vec3 lamp = color_of(KELVIN);
    for (int x = 0; x < img.w; x++) {
        double T = 1000 + 11000.0 * x / (img.w - 1);
        Vec3 scale = color_of(T);
        for (int y = 0; y < 22; y++) img.at(x, y) = std::fabs(T - KELVIN) < 60 ? Vec3{0, 0, 0} : scale;   // the scale from 1000 K to 12000 K
    }
    const Vec3 paint[3] = {{0.8, 0.8, 0.8}, {0.75, 0.08, 0.05}, {0.1, 0.25, 0.7}};   // white, red and blue balls
    for (int y = 24; y < img.h; y++)
        for (int x = 0; x < img.w; x++) {
            Vec3 c = Vec3{0.3, 0.3, 0.3} * (0.25 + 0.5 * (y - 24) / 72.0);
            for (int k = 0; k < 3; k++) {
                double u = (x + 0.5 - 30 - 50 * k) / 22, v = (60 - y - 0.5) / 22, r = u * u + v * v;
                if (r < 1) c = paint[k] * (0.05 + 0.95 * std::max(0.0, dot({u, v, std::sqrt(1 - r)}, normalize({-1, 1.2, 1.2}))));
            }
            c = c * lamp;                                  // the lamp colors everything
            if (WHITE_BALANCE) c = {c.x / std::max(lamp.x, 1e-3), c.y / std::max(lamp.y, 1e-3), c.z / std::max(lamp.z, 1e-3)};
            img.at(x, y) = c;
        }
    img.show();
    double best = 0, peak = 0;
    for (double w = 100; w < 6000; w += 0.5) if (planck(w * 1e-9, KELVIN) > best) { best = planck(w * 1e-9, KELVIN); peak = w; }
    std::printf("strongest wavelength: %.0f nm (the eye sees 380 to 780 nm)\n", peak);
    check("Wien's law: wavelength times temperature, in mm K", peak * 1e-6 * KELVIN, 2.898, 0.01);
}
