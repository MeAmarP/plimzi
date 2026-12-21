# Try Plimzi from Objective-C

Use macOS with the Xcode command line tools and Rust 1.85 or newer. Run `bash bindings/objc/test.sh` from the Plimzi checkout to build the Rust dynamic library and the [Foundation example](test.m) with ARC. Successful tests exit silently.

After importing `PLZImage.h`, create a row of packed RGB8 pixels inside an autorelease pool.

```objc
const uint8_t pixels[] = {255,0,0, 0,255,0, 0,0,255};
NSData *rgb = [NSData dataWithBytes:pixels length:sizeof pixels];
NSData *gray = [PLZImage grayscale:rgb width:3 height:1];
NSLog(@"%@", gray);  // 4c961d in hexadecimal
```

The result contains 76, 150 and 29. Pass it to `[PLZImage blurGray:gray width:3 height:1]` to produce 101, 85 and 69. Try a width of 2. The method returns nil because the byte length no longer matches. Keep the input immutable. This example builds locally on macOS and does not package an iOS framework.
