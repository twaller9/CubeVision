package expo.modules.cubeglasses

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer

/**
 * Converts the DAT SDK's decoded I420 frames to JPEG. Not thread-safe: buffers are reused
 * between calls, so call it from one thread at a time (the frame collector).
 */
object FrameEncoder {
  private var nv21 = ByteArray(0)
  private var u = ByteArray(0)
  private var v = ByteArray(0)
  private val out = ByteArrayOutputStream(256 * 1024)

  /**
   * JPEG of the frame. With [comment], a JPEG comment segment (FF FE) carrying it is put right
   * after SOI; decoders skip comments, the CubeVision server reads frame metadata from it.
   */
  fun i420ToJpeg(buffer: ByteBuffer, width: Int, height: Int, quality: Int, comment: ByteArray? = null): ByteArray? {
    if (width <= 0 || height <= 0) return null
    val ySize = width * height
    val uvSize = ySize / 4
    val needed = ySize + 2 * uvSize
    val src = buffer.duplicate()
    src.rewind()
    if (src.remaining() < needed) return null
    if (nv21.size != needed) {
      nv21 = ByteArray(needed)
      u = ByteArray(uvSize)
      v = ByteArray(uvSize)
    }
    // I420 (Y, U, V planes) -> NV21 (Y, interleaved V/U), which YuvImage understands.
    src.get(nv21, 0, ySize)
    src.get(u, 0, uvSize)
    src.get(v, 0, uvSize)
    var o = ySize
    for (i in 0 until uvSize) {
      nv21[o++] = v[i]
      nv21[o++] = u[i]
    }
    out.reset()
    YuvImage(nv21, ImageFormat.NV21, width, height, null)
        .compressToJpeg(Rect(0, 0, width, height), quality, out)
    val jpeg = out.toByteArray()
    if (comment == null || comment.size > 65000 || jpeg.size < 2) return jpeg
    // FF D8 | FF FE len(2, includes itself) comment | rest of the JPEG after its SOI
    val res = ByteArray(jpeg.size + 4 + comment.size)
    res[0] = 0xFF.toByte()
    res[1] = 0xD8.toByte()
    res[2] = 0xFF.toByte()
    res[3] = 0xFE.toByte()
    val len = comment.size + 2
    res[4] = (len shr 8).toByte()
    res[5] = (len and 0xFF).toByte()
    System.arraycopy(comment, 0, res, 6, comment.size)
    System.arraycopy(jpeg, 2, res, 6 + comment.size, jpeg.size - 2)
    return res
  }
}
