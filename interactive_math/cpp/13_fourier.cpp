#include <complex>
#include "canvas.h"

const double KEEP_BELOW = 10;     // slider 1 48 : keep the waves up to this number of periods
const double KEEP_ABOVE = 0;      // slider 0 30 : remove the waves slower than this
const double STRIPES = 0.25;      // slider 0 0.6 : strength of the stripes that disturb the camera

typedef std::complex<double> C;
const int N = 64;

// The Fourier transform of one line: how much of each wave is in it? inverse = true builds the line again.
std::vector<C> dft(const std::vector<C>& a, bool inverse) {
    std::vector<C> r(N);
    for (int k = 0; k < N; k++)
        for (int n = 0; n < N; n++) r[k] += a[n] * std::polar(1.0, (inverse ? 2 : -2) * PI * ((k * n) % N) / N) / (inverse ? (double)N : 1.0);
    return r;
}

void dft2(std::vector<C>& p, bool inverse) {               // first all rows, then all columns
    std::vector<C> line(N);
    for (int y = 0; y < N; y++) { std::copy(p.begin() + y * N, p.begin() + (y + 1) * N, line.begin()); line = dft(line, inverse); std::copy(line.begin(), line.end(), p.begin() + y * N); }
    for (int x = 0; x < N; x++) {
        for (int y = 0; y < N; y++) line[y] = p[y * N + x];
        line = dft(line, inverse);
        for (int y = 0; y < N; y++) p[y * N + x] = line[y];
    }
}

int main() {
    std::vector<C> photo(N * N);
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++) {                      // a bolt on a plate, then stripes with 20 periods
            double r = std::hypot(x - 32.0, y - 32.0), a = std::atan2(y - 32.0, x - 32.0);
            double hex = r * std::cos(std::fmod(a + 7 * PI / 6, PI / 3) - PI / 6);
            double v = r < 9 ? 0.15 : hex < 20 ? 0.75 : 0.35;
            photo[y * N + x] = v + STRIPES * std::sin(2 * PI * 20 * x / N);
        }
    std::vector<C> waves = photo;
    dft2(waves, false);
    double before = 0, after = 0;
    for (C v : photo) before += std::norm(v);
    for (C v : waves) after += std::norm(v) / (N * N);
    std::vector<C> kept = waves;
    int count = 0;
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++) {
            double f = std::hypot(std::min(x, N - x), std::min(y, N - y));   // periods in the picture
            bool keep = f <= KEEP_BELOW && f >= KEEP_ABOVE;
            count += keep;
            if (!keep) kept[y * N + x] = 0;
        }
    std::vector<C> result = kept;
    dft2(result, true);
    Canvas img(3 * N, 64);
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++) {
            int u = (x + N / 2) % N, v = (y + N / 2) % N;   // slow waves in the middle
            double power = std::log10(1 + std::abs(waves[v * N + u])) / 3.5;
            bool keep = kept[v * N + u] != C(0);
            double a = photo[y * N + x].real(), b = result[y * N + x].real() + (KEEP_ABOVE > 0 ? 0.45 : 0);
            img.at(x, y) = Vec3{a, a, a};
            img.at(N + x, y) = keep ? Vec3{power, 0.75 * power, 0.15 * power} : Vec3{0.12, 0.14, 0.3} * power;
            img.at(2 * N + x, y) = Vec3{b, b, b};
        }
    img.show(false);
    std::printf("left: camera, middle: its waves (gold = kept), right: rebuilt from %d of %d waves\n", count, N * N);
    check("the waves hold the same energy as the picture (Parseval)", after / before, 1, 1e-9);
}
