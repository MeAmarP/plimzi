# Try Plimzi from Java

On Linux, install a JDK, a C compiler and Rust 1.85 or newer. Set `JAVA_HOME` to the JDK directory. From `bindings/java`, run `bash test.sh` to compile the Rust library, generate the JNI header, build the adapter and run [Test.java](Test.java) with JVM native interface checks. Tested on OpenJDK 11.

Try replacing the first red pixel in the test with white. Java bytes are signed, so use `(byte)255` for a full-intensity channel and convert the result back to an unsigned integer when printing.

```java
byte[] rgb = {(byte)255, (byte)255, (byte)255, 0, (byte)255, 0, 0, 0, (byte)255};
byte[] gray = Plimzi.grayscale(rgb, 3, 1);
System.out.println(Byte.toUnsignedInt(gray[0]));  // 255
```

The original assertions will fail until you update both expected arrays. The new grayscale values are 255, 150 and 29. The filtered values are 220, 145 and 69. Keep input arrays unchanged while an operation is running. This checkout builds a local JNI library and classes only.
