#include "canvas.h"

const double PULL = 1.6;         // slider -2 3 : height of the four inner control points
const int STEPS = 14;            // slider 2 40 : curve pieces in each direction
const double AROUND = 30;        // slider 0 360 : walk around the surface, in degrees

// De Casteljau: mix neighbors, then mix the results, until one point is left. No powers are necessary.
Vec3 bezier(Vec3 a, Vec3 b, Vec3 c, Vec3 d, double t) {
    Vec3 ab = mix(a, b, t), bc = mix(b, c, t), cd = mix(c, d, t);
    return mix(mix(ab, bc, t), mix(bc, cd, t), t);
}

int main() {
    Vec3 control[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            bool inner = i % 3 && j % 3;
            control[i][j] = {i - 1.5, inner ? PULL : (i + j) % 6 == 0 ? 0.4 : 0.0, j - 1.5};
        }
    auto surface = [&](double u, double v) {               // four curves in v give the control points of one curve in u
        Vec3 row[4];
        for (int i = 0; i < 4; i++) row[i] = bezier(control[i][0], control[i][1], control[i][2], control[i][3], v);
        return bezier(row[0], row[1], row[2], row[3], u);
    };
    Canvas img(160, 96);
    for (Vec3& p : img.pixels) p = {0.012, 0.012, 0.016};
    double c = std::cos(AROUND * PI / 180), s = std::sin(AROUND * PI / 180);
    auto line = [&](Vec3 a, Vec3 b, Vec3 color) {
        double q[2][2];
        for (int k = 0; k < 2; k++) {
            Vec3 p = k ? b : a;
            double x = c * p.x + s * p.z, z = -s * p.x + c * p.z, depth = 6.5 - 0.9 * z + 0.35 * p.y;
            q[k][0] = 80 + 170 * x / depth;
            q[k][1] = 56 - 170 * (0.92 * p.y - 0.4 * z) / depth;
        }
        img.line(q[0][0], q[0][1], q[1][0], q[1][1], color);
    };
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {                      // the net of control points
            if (i < 3) line(control[i][j], control[i + 1][j], {0.08, 0.13, 0.35});
            if (j < 3) line(control[i][j], control[i][j + 1], {0.08, 0.13, 0.35});
        }
    for (int i = 0; i <= STEPS; i++)
        for (int j = 0; j < STEPS; j++) {
            double u = (double)i / STEPS, v = (double)j / STEPS, w = (double)(j + 1) / STEPS;
            line(surface(u, v), surface(u, w), {0.95, 0.6, 0.1});
            line(surface(v, u), surface(w, u), {0.9, 0.25, 0.12});
        }
    img.show();
    check("the surface starts at its corner point, y", surface(0, 0).y, control[0][0].y, 1e-12);
    double t = 0.3, k = 1 - t;                             // the closed form with powers gives the same point
    Vec3 p = control[1][0] * (k * k * k) + control[1][1] * (3 * k * k * t) + control[1][2] * (3 * k * t * t) + control[1][3] * (t * t * t);
    check("De Casteljau minus the closed form", length(bezier(control[1][0], control[1][1], control[1][2], control[1][3], t) - p), 0, 1e-12);
}
