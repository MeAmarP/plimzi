#import "PLZImage.h"
#include "../native/plimzi.h"

static NSData *filter(uint32_t op, NSData *input, NSUInteger w, NSUInteger h) {
    NSUInteger channels = op == PLIMZI_GRAYSCALE ? 3 : 1;
    if (!w || !h || w > NSUIntegerMax / h / channels ||
        input.length != w * h * channels) {
        return nil;
    }
    NSMutableData *out = [NSMutableData dataWithLength:w * h];
    int32_t status = plimzi_filter_u8(op, input.bytes, input.length, w, h,
                                      out.mutableBytes, out.length);
    return status == 0 ? [out copy] : nil;
}

@implementation PLZImage
+ (NSData *)grayscale:(NSData *)rgb width:(NSUInteger)w height:(NSUInteger)h {
    return filter(PLIMZI_GRAYSCALE, rgb, w, h);
}
+ (NSData *)blurGray:(NSData *)gray width:(NSUInteger)w height:(NSUInteger)h {
    return filter(PLIMZI_BLUR_GRAY, gray, w, h);
}
@end
