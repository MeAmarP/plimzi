#ifndef PLIMZI_H
#define PLIMZI_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define PLIMZI_GRAYSCALE 1u
#define PLIMZI_BLUR_GRAY 2u

/* Tightly packed rows. The caller owns disjoint input and output buffers.
 * Keep both initialized and live for the entire call. Input is RGB8 for grayscale and Gray8
 * for blur. Output is Gray8. Both byte lengths must be exact.
 * Returns 0 on success, 1 on invalid arguments and 2 on internal failure. */
int32_t plimzi_filter_u8(uint32_t op, const uint8_t *src, size_t src_len,
                        size_t width, size_t height, uint8_t *dst, size_t dst_len);

#ifdef __cplusplus
}
#endif
#endif
