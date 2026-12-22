#include <chrono>
#include "canvas.h"

const int BALLS = 2000;        // slider 10 20000 : number of balls in the scene
const int LEAF = 4;            // slider 1 64 : a box with this many balls is not split again

struct Ball { Vec3 c; double r; };
struct Box { Vec3 lo{1e9, 1e9, 1e9}, hi{-1e9, -1e9, -1e9}; };
struct Node { Box box; int first, count, left, right; };
std::vector<Ball> balls;
std::vector<Node> nodes;
long tests = 0;

double axis(Vec3 v, int k) { return k == 0 ? v.x : k == 1 ? v.y : v.z; }

int build(int first, int count) {
    Node n{{}, first, count, -1, -1};
    for (int i = first; i < first + count; i++) {
        Vec3 r{balls[i].r, balls[i].r, balls[i].r}, a = balls[i].c - r, b = balls[i].c + r;
        n.box.lo = {std::min(n.box.lo.x, a.x), std::min(n.box.lo.y, a.y), std::min(n.box.lo.z, a.z)};
        n.box.hi = {std::max(n.box.hi.x, b.x), std::max(n.box.hi.y, b.y), std::max(n.box.hi.z, b.z)};
    }
    int id = (int)nodes.size();
    nodes.push_back(n);
    if (count > LEAF) {                                  // split at the median of the longest side
        Vec3 d = n.box.hi - n.box.lo;
        int k = d.x > d.y && d.x > d.z ? 0 : d.y > d.z ? 1 : 2, half = count / 2;
        std::nth_element(balls.begin() + first, balls.begin() + first + half, balls.begin() + first + count,
                         [k](const Ball& a, const Ball& b) { return axis(a.c, k) < axis(b.c, k); });
        int l = build(first, half), r = build(first + half, count - half);
        nodes[id].left = l;
        nodes[id].right = r;
    }
    return id;
}

double hit_ball(Vec3 o, Vec3 d, const Ball& b) {
    tests++;
    Vec3 oc = o - b.c;
    double half = dot(oc, d), disc = half * half - dot(oc, oc) + b.r * b.r;
    return disc < 0 ? 1e9 : -half - std::sqrt(disc) > 0 ? -half - std::sqrt(disc) : 1e9;
}

bool hit_box(Vec3 o, Vec3 d, const Box& b, double best) {   // enter all three pairs of walls before leaving one
    tests++;
    double in = 0, out = best;
    for (int k = 0; k < 3; k++) {
        double a = (axis(b.lo, k) - axis(o, k)) / axis(d, k), c = (axis(b.hi, k) - axis(o, k)) / axis(d, k);
        in = std::max(in, std::min(a, c));
        out = std::min(out, std::max(a, c));
    }
    return in <= out;
}

void walk(int id, Vec3 o, Vec3 d, double& best, int& which) {
    const Node& n = nodes[id];
    if (!hit_box(o, d, n.box, best)) return;             // the ray misses the box: skip everything inside
    if (n.left >= 0) { walk(n.left, o, d, best, which); walk(n.right, o, d, best, which); return; }
    for (int i = n.first; i < n.first + n.count; i++) {
        double t = hit_ball(o, d, balls[i]);
        if (t < best) { best = t; which = i; }
    }
}

int main() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(-1, 1);
    for (int i = 0; i < BALLS; i++) balls.push_back({{3.4 * u(rng), 2 * u(rng), -6 + 2 * u(rng)}, 1.6 / std::cbrt(BALLS) * 0.35});
    build(0, BALLS);
    Canvas img(160, 96);
    double seconds[2];
    long count[2], different = 0;
    std::vector<double> depth(img.w * img.h);
    for (int tree : {1, 0}) {                            // the same picture twice: with the tree, then without it
        tests = 0;
        int step = tree ? 1 : 8;                         // without the tree, each 8th row is enough to measure
        auto start = std::chrono::steady_clock::now();
        for (int y = 0; y < img.h; y += step)
            for (int x = 0; x < img.w; x++) {
                Vec3 d = normalize({(x + 0.5 - 80) / 110, (48 - y - 0.5) / 110, -1});
                double best = 1e9;
                int which = -1;
                if (tree) walk(0, {0, 0, 0}, d, best, which);
                else for (int i = 0; i < BALLS; i++) { double t = hit_ball({0, 0, 0}, d, balls[i]); if (t < best) { best = t; which = i; } }
                if (!tree) { different += best != depth[y * img.w + x]; continue; }
                depth[y * img.w + x] = best;
                if (which < 0) { img.at(x, y) = {0.015, 0.015, 0.02}; continue; }
                Vec3 n = normalize(d * best - balls[which].c);
                img.at(x, y) = mix({0.95, 0.55, 0.1}, {0.15, 0.3, 0.9}, clamp01((best - 4) / 4)) * (0.1 + 0.9 * std::max(0.0, dot(n, normalize({-1, 1, 1}))));
            }
        seconds[tree] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() * step;
        count[tree] = tests * step;
    }
    img.show();
    std::printf("each ball for each ray: %.1f tests per ray, %.1f ms\n", count[0] / 15360.0, 1000 * seconds[0]);
    std::printf("with the tree:          %.1f tests per ray, %.1f ms\n", count[1] / 15360.0, 1000 * seconds[1]);
    check("rays with a different answer", different, 0, 0);
}
