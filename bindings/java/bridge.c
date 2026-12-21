#include "org_plimzi_Plimzi.h"
#include "../native/plimzi.h"

JNIEXPORT jint JNICALL Java_org_plimzi_Plimzi_filter(
    JNIEnv *env, jclass cls, jint op, jbyteArray input,
    jint width, jint height, jbyteArray output) {
    (void)cls;
    if (!input || !output || width <= 0 || height <= 0 ||
        (*env)->IsSameObject(env, input, output)) return 1;

    jsize src_len = (*env)->GetArrayLength(env, input);
    jsize dst_len = (*env)->GetArrayLength(env, output);
    jbyte *src = (*env)->GetByteArrayElements(env, input, NULL);
    if (!src) return 2;
    jbyte *dst = (*env)->GetByteArrayElements(env, output, NULL);
    if (!dst) {
        (*env)->ReleaseByteArrayElements(env, input, src, JNI_ABORT);
        return 2;
    }
    jint status = plimzi_filter_u8(op, (const uint8_t *)src, src_len, width,
                                   height, (uint8_t *)dst, dst_len);
    (*env)->ReleaseByteArrayElements(env, output, dst, 0);
    (*env)->ReleaseByteArrayElements(env, input, src, JNI_ABORT);
    return status;
}
