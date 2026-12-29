#include "canvas.h"

const double SKEW = 0.4;          // slider -1.5 1.5 : lean of the letter
const double SQUEEZE = 0.6;       // slider 0 1.5 : height of the letter; 0 flattens it to a line
const double ANGLE = 25;          // slider -180 180 : turn in degrees

typedef std::vector<std::vector<double>> Matrix;

// Gauss-Jordan: do the same row steps to A and to the identity I. When A has become I, I has become the inverse.
bool invert(Matrix a, Matrix& inverse) {
    int n = (int)a.size();
    inverse = Matrix(n, std::vector<double>(n));
    for (int i = 0; i < n; i++) inverse[i][i] = 1;
    for (int c = 0; c < n; c++) {
        int best = c;                                      // the largest number of the column gives the smallest rounding error
        for (int r = c; r < n; r++) if (std::fabs(a[r][c]) > std::fabs(a[best][c])) best = r;
        if (std::fabs(a[best][c]) < 1e-12) return false;   // a direction is lost: no inverse exists
        std::swap(a[c], a[best]);
        std::swap(inverse[c], inverse[best]);
        double pivot = a[c][c];
        for (int j = 0; j < n; j++) { a[c][j] /= pivot; inverse[c][j] /= pivot; }
        for (int r = 0; r < n; r++) {
            double factor = a[r][c];
            if (r != c) for (int j = 0; j < n; j++) { a[r][j] -= factor * a[c][j]; inverse[r][j] -= factor * inverse[c][j]; }
        }
    }
    return true;
}

bool letter(double x, double y) {                          // the letter R in a square from -1 to 1
    if (std::fabs(x) > 0.7 || std::fabs(y) > 1) return false;
    if (x < -0.35) return true;
    double ring = std::hypot(x - 0.12, (y - 0.45) * 1.05);
    if (y > -0.1 && ring < 0.57 && (ring > 0.24)) return true;
    return y <= 0.05 && std::fabs(x - (0.45 - 0.62 * (y + 1)) - 0.02) < 0.21;
}

int main() {
    double c = std::cos(ANGLE * PI / 180), s = std::sin(ANGLE * PI / 180);
    // Lean and squeeze first, then turn, then shift to the right half of the picture.
    Matrix m = {{c, c * SKEW - s * SQUEEZE, 1.9}, {s, s * SKEW + c * SQUEEZE, 0}, {0, 0, 1}}, inverse;
    bool ok = invert(m, inverse);
    Canvas img(160, 96);
    for (int y = 0; y < img.h; y++)
        for (int x = 0; x < img.w; x++) {
            double X = (x + 0.5 - 45) / 35, Y = (48 - y - 0.5) / 35;
            Vec3 color{0.015, 0.015, 0.02};
            if (letter(X, Y)) color = {0.25, 0.27, 0.32};
            // For each pixel ask: where did it come from? The inverse answers, and no pixel stays empty.
            if (ok && letter(inverse[0][0] * X + inverse[0][1] * Y + inverse[0][2], inverse[1][0] * X + inverse[1][1] * Y + inverse[1][2])) color = {0.95, 0.6, 0.1};
            img.at(x, y) = color;
        }
    img.show();
    if (!ok) std::printf("this matrix has no inverse: it presses the letter flat, and no step can undo that\n");
    else for (auto& row : inverse) std::printf("%8.3f %8.3f %8.3f\n", row[0], row[1], row[2]);
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> u(-1, 1);
    double worst = 0;
    Matrix a(6, std::vector<double>(6)), b;
    for (auto& row : a) for (double& v : row) v = u(rng);
    invert(a, b);
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            double sum = 0;
            for (int k = 0; k < 6; k++) sum += a[i][k] * b[k][j];
            worst = std::max(worst, std::fabs(sum - (i == j)));
        }
    check("largest error of A times its inverse, 6 x 6", worst, 0, 1e-10);
}
