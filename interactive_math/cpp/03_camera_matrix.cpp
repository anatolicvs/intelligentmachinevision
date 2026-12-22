#include "canvas.h"

const double AROUND = 35;          // slider 0 360 : walk around the scene, in degrees
const double HEIGHT = 2.2;         // slider 0.2 6 : height of the camera in m
const double DISTANCE = 6;         // slider 3 14 : distance of the camera in m
const bool ORTHOGRAPHIC = false;   // slider 0 1 : 0 = perspective, 1 = orthographic

struct Mat4 {
    double m[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    Mat4 operator*(const Mat4& b) const {
        Mat4 r;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) {
                r.m[i][j] = 0;
                for (int k = 0; k < 4; k++) r.m[i][j] += m[i][k] * b.m[k][j];
            }
        return r;
    }
    // A point is a column (x, y, z, 1). The fourth result w divides the other three.
    Vec3 point(Vec3 p) const {
        double r[4];
        for (int i = 0; i < 4; i++) r[i] = m[i][0] * p.x + m[i][1] * p.y + m[i][2] * p.z + m[i][3];
        return {r[0] / r[3], r[1] / r[3], r[2] / r[3]};
    }
};

// The world seen from the camera: three axes in the rows, then the shift. The camera looks along -z.
Mat4 look_at(Vec3 eye, Vec3 target) {
    Vec3 back = normalize(eye - target), right = normalize(cross({0, 1, 0}, back)), up = cross(back, right);
    Mat4 r;
    int i = 0;
    for (Vec3 a : {right, up, back}) { r.m[i][0] = a.x; r.m[i][1] = a.y; r.m[i][2] = a.z; r.m[i][3] = -dot(a, eye); i++; }
    return r;
}

int main() {
    Canvas img(160, 96);
    for (Vec3& p : img.pixels) p = {0.012, 0.012, 0.016};
    double angle = AROUND * PI / 180;
    Vec3 eye{DISTANCE * std::sin(angle), HEIGHT, DISTANCE * std::cos(angle)}, target{0, 0.6, 0};
    Mat4 view = look_at(eye, target), projection;
    double focal = 1.8, aspect = (double)img.w / img.h, size = focal / DISTANCE;
    projection.m[0][0] = (ORTHOGRAPHIC ? size : focal) / aspect;
    projection.m[1][1] = ORTHOGRAPHIC ? size : focal;
    if (!ORTHOGRAPHIC) { projection.m[3][2] = -1; projection.m[3][3] = 0; }   // w = -z: far things get small
    Mat4 all = projection * view;
    auto segment = [&](Vec3 a, Vec3 b, Vec3 color) {
        for (int i = 0; i < 24; i++) {                  // short pieces: a piece behind the camera is left out
            Vec3 p = mix(a, b, i / 24.0), q = mix(a, b, (i + 1) / 24.0);
            if (view.point(p).z > -0.1 || view.point(q).z > -0.1) continue;
            Vec3 s = all.point(p), t = all.point(q);
            img.line((s.x + 1) * img.w / 2, (1 - s.y) * img.h / 2, (t.x + 1) * img.w / 2, (1 - t.y) * img.h / 2, color);
        }
    };
    for (int i = -4; i <= 4; i++) {
        segment({(double)i, 0, -4}, {(double)i, 0, 4}, {0.10, 0.10, 0.13});
        segment({-4, 0, (double)i}, {4, 0, (double)i}, {0.10, 0.10, 0.13});
    }
    for (int k = 0; k < 3; k++) {                       // three boxes: one matrix for each places the same box
        Mat4 place;
        double turn = k * 0.5, scale = 0.5 + 0.15 * k;
        place.m[0][0] = place.m[2][2] = scale * std::cos(turn);
        place.m[0][2] = scale * std::sin(turn);
        place.m[2][0] = -scale * std::sin(turn);
        place.m[1][1] = place.m[1][3] = scale;
        place.m[0][3] = 2.0 * (k - 1);
        Vec3 color[3] = {{0.95, 0.6, 0.1}, {0.9, 0.2, 0.12}, {0.3, 0.55, 1}};
        for (int c = 0; c < 8; c++)
            for (int bit : {1, 2, 4})
                if (!(c & bit)) {
                    auto corner = [&](int q) { return place.point({q & 1 ? 1.0 : -1.0, q & 2 ? 1.0 : -1.0, q & 4 ? 1.0 : -1.0}); };
                    segment(corner(c), corner(c | bit), color[k]);
                }
    }
    img.show();
    check("the target lies straight ahead, x", all.point(target).x, 0, 1e-9);
    check("distance from the camera to the target", -view.point(target).z, length(eye - target), 1e-9);
}
