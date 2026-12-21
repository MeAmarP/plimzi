// Gray8 kernels. Callers validate image shape and reserve the outer pixel ring.
__device__ int fast9(const unsigned char* image, int w, int h, int x, int y) {
    if (x < 3 || y < 3 || x >= w-3 || y >= h-3) return 0;
    const int dx[] = {0,1,2,3,3,3,2,1,0,-1,-2,-3,-3,-3,-2,-1};
    const int dy[] = {-3,-3,-2,-1,0,1,2,3,3,3,2,1,0,-1,-2,-3};
    int delta[16];
    for (int k = 0; k < 16; ++k)
        delta[k] = image[(y+dy[k])*w+x+dx[k]] - image[y*w+x];
    int score = 0;
    for (int k = 0; k < 16; ++k) {
        int lo = 255, hi = -255;
        for (int j = 0; j < 9; ++j) {
            const int v = delta[(k+j)&15];
            lo = min(lo,v);
            hi = max(hi,v);
        }
        score = max(score,max(lo,-hi));
    }
    return score;
}

__device__ int peak(const unsigned char* a, int w, int h, int x, int y, int cutoff) {
    const int score = fast9(a,w,h,x,y);
    if (score <= cutoff) return 0;
    for (int v = -1; v <= 1; ++v) {
        for (int u = -1; u <= 1; ++u) {
            const int other = fast9(a,w,h,x+u,y+v);
            if (other > score || (other == score && (v < 0 || (v == 0 && u < 0))))
                return 0;
        }
    }
    return score;
}

__device__ int matching(const unsigned char* a, const unsigned char* b,
        int w, int h, int x, int y, int radius, bool stereo) {
    if (x == 0 || y == 0 || x == w-1 || y == h-1) return 255;
    int best = 9*255+1, bx = 0, by = 0;
    const int ry = stereo ? 0 : radius;
    for (int dy = max(-ry,1-y); dy <= min(ry,h-2-y); ++dy) {
        for (int dx = max(-radius,1-x); dx <= min(stereo ? 0 : radius,w-2-x); ++dx) {
            int cost = 0;
            for (int t = -1; t <= 1; ++t) {
                for (int s = -1; s <= 1; ++s) {
                    const int i = (y+t)*w+x+s;
                    const int j = (y+dy+t)*w+x+dx+s;
                    cost += abs(a[i]-b[j]);
                }
            }
            // Prefer smaller displacements. Raster order breaks remaining ties.
            if (cost < best || (cost == best && abs(dx)+abs(dy) < abs(bx)+abs(by))) {
                best = cost;
                bx = dx;
                by = dy;
            }
        }
    }
    return stereo ? -bx : (bx+7) | ((by+7)<<4);
}
