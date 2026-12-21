// One thread per output byte. Index products are bounded by the host plan.
extern "C" __global__ void image_kernel(
    const unsigned char* a, const unsigned char* b, unsigned char* dst,
    unsigned w, unsigned h, unsigned c, unsigned ow, unsigned n,
    unsigned op, unsigned parameter) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (op == 0) {
        const unsigned j = i * c;
        dst[i] = c == 1 ? a[i] :
            (299 * a[j] + 587 * a[j+1] + 114 * a[j+2] + 500) / 1000;
    } else if (op == 1) {
        const int x = (i / c) % w, y = (i / c) / w;
        unsigned sum = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            const unsigned v = min(max(y + dy, 0), int(h) - 1);
            for (int dx = -1; dx <= 1; ++dx) {
                const unsigned u = min(max(x + dx, 0), int(w) - 1);
                sum += a[(v * w + u) * c + i % c];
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
    }
}
