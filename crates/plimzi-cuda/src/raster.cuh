// Packed read-only image view. The host bounds width * height * channels
// and supplies a valid channel index. Signed 64-bit offsets allow neighbors
// beyond either edge even for images close to the kernel index limit.
struct Raster {
    const unsigned char* data;
    unsigned width, height, channels;

    __device__ unsigned sample(long long x, long long y, unsigned channel) const {
        const unsigned u = x < 0 ? 0 : (x >= width ? width - 1 : unsigned(x));
        const unsigned v = y < 0 ? 0 : (y >= height ? height - 1 : unsigned(y));
        return data[(v * width + u) * channels + channel];
    }
};

__device__ unsigned char pyr_down(Raster src, unsigned x, unsigned y, unsigned channel) {
    const unsigned weights[] = {1, 4, 6, 4, 1};
    unsigned sum = 0;
    for (int j = 0; j < 5; ++j) {
        for (int i = 0; i < 5; ++i) {
            sum += weights[i] * weights[j] * src.sample(2LL*x+i-2, 2LL*y+j-2, channel);
        }
    }
    return (sum + 128) / 256;
}
