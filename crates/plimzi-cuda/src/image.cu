// One thread per output byte. Index products are bounded by the host plan.
extern "C" __global__ void image_kernel(
    const unsigned char* a, const unsigned char* b, unsigned char* dst,
    unsigned w, unsigned h, unsigned c, unsigned ow, unsigned n,
    unsigned op, unsigned parameter) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Raster src{a, w, h, c};
    if (op == 0) {
        const unsigned j = i * c;
        dst[i] = c == 1 ? a[i] :
            (299 * a[j] + 587 * a[j+1] + 114 * a[j+2] + 500) / 1000;
    } else if (op == 1) {
        const int x = (i / c) % w, y = (i / c) / w;
        unsigned sum = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                sum += src.sample(x + dx, y + dy, i % c);
            }
        }
        dst[i] = (sum + 4) / 9;
    } else if (op == 2) {
        const unsigned oh = n / c / ow;
        const unsigned x = (i / c) % ow, y = i / c / ow;
        const unsigned u = (unsigned long long)x * w / ow;
        const unsigned v = (unsigned long long)y * h / oh;
        dst[i] = a[(v * w + u) * c + i % c];
    } else if (op == 3) {
        dst[i] = min(255, a[i] + b[i]);
    } else if (op == 4) {
        dst[i] = a[i] > parameter ? 255 : 0;
    } else if (op == 5) {
        dst[i] = abs(a[i]-b[i]) > parameter ? 255 : 0;
    } else if (op == 6) {
        dst[i] = peak(a,w,h,i%w,i/w,parameter);
    } else if (op == 7 || op == 8) {
        dst[i] = matching(a,b,w,h,i%w,i/w,parameter,op == 7);
    } else if (op == 9) {
        dst[i] = pyr_down(src, (i / c) % ow, (i / c) / ow, i % c);
    } else if (op == 10) {
        const unsigned x = i % w, y = i / w;
        dst[i] = 0;
        for (unsigned k = 0; k < parameter; ++k) {
            const unsigned char* stage = b + 6 * k;
            const unsigned u = x + stage[0], v = y + stage[1];
            const unsigned r = x + stage[2], s = y + stage[3];
            if (u >= w || r >= w || v >= h || s >= h) return;
            const int minimum = stage[4] + 256 * stage[5] - 255;
            if (a[v * w + u] - a[s * w + r] < minimum) return;
        }
        dst[i] = 255;
    }
}
