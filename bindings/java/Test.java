import java.util.Arrays;
import org.plimzi.Plimzi;

class Test {
    public static void main(String[] args) {
        byte[] rgb = {-1,0,0, 0,-1,0, 0,0,-1};
        byte[] gray = Plimzi.grayscale(rgb, 3, 1);
        if (!Arrays.equals(gray, new byte[]{76, (byte)150, 29})) throw new AssertionError();
        if (!Arrays.equals(Plimzi.blurGray(gray, 3, 1), new byte[]{101,85,69})) {
            throw new AssertionError();
        }
        for (int width : new int[]{0, 1, Integer.MAX_VALUE}) {
            try {
                Plimzi.grayscale(rgb, width, 1);
                throw new AssertionError("Invalid width accepted");
            } catch (IllegalArgumentException expected) {
                // Correctly rejected before allocating output.
            }
        }
    }
}
