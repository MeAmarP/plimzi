package org.plimzi;

/** Grayscale and box filtering on tightly packed, row-major pixels. */
public final class Plimzi {
    static { System.loadLibrary("plimzi_jni"); }
    private Plimzi() {}

    public static byte[] grayscale(byte[] rgb, int width, int height) {
        return process(1, rgb, width, height, 3);
    }

    public static byte[] blurGray(byte[] gray, int width, int height) {
        return process(2, gray, width, height, 1);
    }

    private static byte[] process(int op, byte[] data, int w, int h, int channels) {
        if (w <= 0 || h <= 0 || (long) w * h > Integer.MAX_VALUE / channels
                || data.length != w * h * channels) {
            throw new IllegalArgumentException("Expected packed pixels and positive dimensions");
        }
        byte[] result = new byte[w * h];
        if (filter(op, data, w, h, result) != 0) {
            throw new IllegalStateException("Native image operation failed");
        }
        return result;
    }

    private static native int filter(int op, byte[] input, int width, int height, byte[] output);
}
