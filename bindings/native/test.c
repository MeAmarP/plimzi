#include "plimzi.h"
#include <assert.h>
#include <string.h>

int main(void) {
    uint8_t rgb[] = {255,0,0, 0,255,0, 0,0,255};
    uint8_t gray[3] = {0}, out[3] = {0};
    assert(plimzi_filter_u8(PLIMZI_GRAYSCALE, rgb, 9, 3, 1, gray, 3) == 0);
    assert(memcmp(gray, (uint8_t[]){76,150,29}, 3) == 0);
    assert(plimzi_filter_u8(PLIMZI_BLUR_GRAY, gray, 3, 3, 1, out, 3) == 0);
    assert(memcmp(out, (uint8_t[]){101,85,69}, 3) == 0);
    assert(plimzi_filter_u8(1, NULL, 9, 3, 1, out, 3) == 1);
    assert(plimzi_filter_u8(1, rgb, 9, 3, 1, rgb + 2, 3) == 1);
    assert(plimzi_filter_u8(1, rgb, 9, 3, 1, out, 2) == 1);
    assert(plimzi_filter_u8(1, rgb, 9, SIZE_MAX, 2, out, 3) == 1);
    assert(plimzi_filter_u8(0, rgb, 9, 3, 1, out, 3) == 1);
    assert(memcmp(out, (uint8_t[]){101,85,69}, 3) == 0);
}
