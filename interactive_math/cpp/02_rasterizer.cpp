#include "canvas.h"

const double TURN = 35;             // slider 0 360 : turn of the box in degrees
const bool DEPTH_BUFFER = true;     // slider 0 1 : 1 = keep the nearest surface, 0 = the last triangle wins
const bool PERSPECTIVE = true;      // slider 0 1 : 1 = divide by depth before mixing, 0 = mix in the picture

struct Corner { double x, y, depth, u, v; };   // pixel position, distance to the camera, texture position

double edge(Corner a, Corner b, double x, double y) { return (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x); }

int main() {
    Canvas img(160, 96);
    std::vector<double> nearest(img.w * img.h, 1e9);
    // The perspective projection: x' = f X / Z. A box corner at depth Z lands on this pixel.
    double f = 92, c = std::cos(TURN * PI / 180), s = std::sin(TURN * PI / 180);
    auto project = [&](Vec3 p, double u, double v) {
        double X = c * p.x + s * p.z, Z = 4 - s * p.x + c * p.z, Y = p.y - 0.18 * (Z - 4);
        return Corner{80 + f * X / Z, 48 - f * Y / Z, Z, u, v};
    };
    const Vec3 axis[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, color[3] = {{0.95, 0.6, 0.08}, {0.15, 0.5, 0.35}, {0.2, 0.35, 0.85}};
    long tested = 0, written = 0;
    for (int k = 0; k < 6; k++) {                       // six sides, two triangles each
        Vec3 n = axis[k % 3] * (k < 3 ? 1 : -1), a = axis[(k + 1) % 3], b = axis[(k + 2) % 3];
        Corner q[4] = {project(n - a - b, 0, 0), project(n + a - b, 1, 0), project(n + a + b, 1, 1), project(n - a + b, 0, 1)};
        for (int half = 0; half < 2; half++) {
            Corner A = q[0], B = q[1 + half], C = q[2 + half];
            double area = edge(A, B, C.x, C.y);
            for (int y = 0; y < img.h; y++)
                for (int x = 0; x < img.w; x++) {
                    double px = x + 0.5, py = y + 0.5;
                    double wa = edge(B, C, px, py) / area, wb = edge(C, A, px, py) / area, wc = 1 - wa - wb;
                    tested++;
                    if (wa < 0 || wb < 0 || wc < 0) continue;            // outside one of the three edges
                    double z = 1 / (wa / A.depth + wb / B.depth + wc / C.depth);   // 1/z is linear in the picture
                    if (PERSPECTIVE) { wa *= z / A.depth; wb *= z / B.depth; wc *= z / C.depth; }
                    double u = wa * A.u + wb * B.u + wc * C.u, v = wa * A.v + wb * B.v + wc * C.v;
                    if (DEPTH_BUFFER && z >= nearest[y * img.w + x]) continue;   // something nearer is there
                    nearest[y * img.w + x] = z;
                    written++;
                    bool dark = ((int)(u * 6) + (int)(v * 6)) % 2;
                    img.at(x, y) = color[k % 3] * (dark ? 0.25 : 1.0);
                }
        }
    }
    img.show();
    std::printf("%ld pixel tests, %ld writes\n", tested, written);
    Corner a{0, 0, 1, 0, 0}, b{4, 0, 1, 0, 0}, d{0, 4, 1, 0, 0};
    check("area from the edge function", edge(a, b, d.x, d.y) / 2, 8, 1e-12);
}
