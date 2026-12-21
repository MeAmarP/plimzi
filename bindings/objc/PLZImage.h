#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// Packed RGB8 to Gray8 or Gray8 box filtering. Returns nil on invalid layout.
@interface PLZImage : NSObject
+ (nullable NSData *)grayscale:(NSData *)rgb width:(NSUInteger)w height:(NSUInteger)h;
+ (nullable NSData *)blurGray:(NSData *)gray width:(NSUInteger)w height:(NSUInteger)h;
@end

NS_ASSUME_NONNULL_END
