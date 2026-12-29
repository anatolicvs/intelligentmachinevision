#include <map>
#include <sstream>
#include "canvas.h"

const int SPLITS = 2;            // slider 0 4 : each split turns one triangle into four
const bool SMOOTH = false;       // slider 0 1 : 0 = one normal for each triangle, 1 = mixed corner normals
const double LAMP = -40;         // slider -90 90 : direction of the lamp in degrees

// A mesh file in the OBJ format. "v" is a corner. "f" is a face with the numbers of its corners, counted from 1.
const char* OBJ = R"(
v  1  0  0
v -1  0  0
v  0  1  0
v  0 -1  0
v  0  0  1
v  0  0 -1
f 1 3 5
f 3 2 5
f 2 4 5
f 4 1 5
f 3 1 6
f 2 3 6
f 4 2 6
f 1 4 6
)";

struct Face { int a, b, c; };

int main() {
    std::vector<Vec3> corner;
    std::vector<Face> face;
    std::istringstream file(OBJ);
    for (std::string word; file >> word;) {
        if (word == "v") { Vec3 p; file >> p.x >> p.y >> p.z; corner.push_back(p); }
        if (word == "f") { Face f; file >> f.a >> f.b >> f.c; face.push_back({f.a - 1, f.b - 1, f.c - 1}); }
    }
    for (int s = 0; s < SPLITS; s++) {                 // split each edge in the middle and push the new corner to the sphere
        std::map<std::pair<int, int>, int> middle;     // neighbors share the new corner
        auto split = [&](int i, int j) {
            auto key = std::minmax(i, j);
            auto found = middle.find(key);
            if (found != middle.end()) return found->second;
            corner.push_back(normalize(corner[i] + corner[j]));
            return middle[key] = (int)corner.size() - 1;
        };
        std::vector<Face> next;
        for (Face f : face) {
            int ab = split(f.a, f.b), bc = split(f.b, f.c), ca = split(f.c, f.a);
            next.insert(next.end(), {{f.a, ab, ca}, {ab, f.b, bc}, {ca, bc, f.c}, {ab, bc, ca}});
        }
        face = next;
    }
    std::vector<Vec3> normal(corner.size());
    double area = 0;
    for (Face f : face) {                              // the cross product points outward; its length is twice the area
        Vec3 n = cross(corner[f.b] - corner[f.a], corner[f.c] - corner[f.a]);
        area += length(n) / 2;
        for (int i : {f.a, f.b, f.c}) normal[i] = normal[i] + n;
    }
    Canvas img(160, 96);
    Vec3 light = normalize({std::sin(LAMP * PI / 180), 0.6, std::cos(LAMP * PI / 180)});
    std::vector<double> depth(img.w * img.h, -1e9);
    for (Face f : face) {
        Vec3 A = corner[f.a], B = corner[f.b], C = corner[f.c], flat = normalize(cross(B - A, C - A));
        double twice = (B.x - A.x) * (C.y - A.y) - (B.y - A.y) * (C.x - A.x);
        if (twice <= 0) continue;                      // this side looks away from the camera
        for (int y = 0; y < img.h; y++)
            for (int x = 0; x < img.w; x++) {
                double px = (x + 0.5 - 80) / 43, py = (48 - y - 0.5) / 43;
                double v = ((B.x - A.x) * (py - A.y) - (B.y - A.y) * (px - A.x)) / twice;
                double u = ((px - A.x) * (C.y - A.y) - (py - A.y) * (C.x - A.x)) / twice;
                if (u < 0 || v < 0 || u + v > 1) continue;
                double z = A.z + u * (B.z - A.z) + v * (C.z - A.z);
                if (z <= depth[y * img.w + x]) continue;
                depth[y * img.w + x] = z;
                Vec3 n = SMOOTH ? normalize(normal[f.a] * (1 - u - v) + normal[f.b] * u + normal[f.c] * v) : flat;
                img.at(x, y) = Vec3{0.95, 0.6, 0.12} * (0.06 + 0.94 * std::max(0.0, dot(n, light)));
            }
    }
    img.show();
    std::printf("%zu corners, %zu triangles, area %.3f (the sphere has %.3f)\n", corner.size(), face.size(), area, 4 * PI);
    int edges = (int)face.size() * 3 / 2;              // Euler: corners - edges + faces = 2 for each closed mesh without a hole
    check("corners - edges + faces", (double)corner.size() - edges + face.size(), 2, 0);
}
