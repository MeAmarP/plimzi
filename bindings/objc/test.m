#import "PLZImage.h"
#include <assert.h>

int main(void) {
    @autoreleasepool {
        const uint8_t rgb[] = {255,0,0, 0,255,0, 0,0,255};
        const uint8_t expected[] = {76,150,29};
        const uint8_t filtered[] = {101,85,69};
        NSData *input = [NSData dataWithBytes:rgb length:sizeof rgb];
        NSData *gray = [PLZImage grayscale:input width:3 height:1];
        assert([gray isEqualToData:[NSData dataWithBytes:expected length:3]]);
        NSData *blur = [PLZImage blurGray:gray width:3 height:1];
        assert([blur isEqualToData:[NSData dataWithBytes:filtered length:3]]);
        assert([PLZImage grayscale:input width:NSUIntegerMax height:2] == nil);
        assert([PLZImage grayscale:input width:2 height:1] == nil);
        assert([PLZImage blurGray:gray width:0 height:1] == nil);
    }
    return 0;
}
