package com.example.hdr.domain

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.util.Base64
import com.google.gson.Gson
import okhttp3.ConnectionSpec
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.ByteArrayOutputStream
import java.nio.ByteOrder
import java.util.concurrent.TimeUnit

/**
 * Remote inference engine: Sends 3 images and exposure values to
 * a host computer running the inference server.
 *
 * Server expects REST API:
 *   POST /infer
 *   Multipart form data:
 *     - image1, image2, image3 (JPEG binary)
 *     - exp1, exp2, exp3 (float)
 *     - model_name (string, optional)
 *   Response JSON:
 *     - hdr_output (base64 encoded RGB float32 array)
 *     - status (success/error)
 *     - processing_time_ms (long)
 */
class RemoteInferenceEngine(private val context: Context) : AutoCloseable {

    private var client: OkHttpClient? = null

    data class RemoteInferenceResponse(
        val status: String,
        val processing_time_ms: Long? = null,
        val hdr_output: String? = null,  // base64 encoded float array
        val error: String? = null,
    )

    private data class PatchCoord(val y: Int, val x: Int)

    fun initialize(serverUrl: String, timeoutSeconds: Int) {
        client = OkHttpClient.Builder()
            .connectionSpecs(listOf(ConnectionSpec.CLEARTEXT, ConnectionSpec.MODERN_TLS))
            .connectTimeout(timeoutSeconds.toLong(), TimeUnit.SECONDS)
            .readTimeout(timeoutSeconds.toLong(), TimeUnit.SECONDS)
            .writeTimeout(timeoutSeconds.toLong(), TimeUnit.SECONDS)
            .build()
    }

    /**
     * Convert bitmap to JPEG bytes with specified quality
     */
    private fun bitmapToJpeg(bitmap: Bitmap, quality: Int = 95): ByteArray {
        val stream = ByteArrayOutputStream()
        bitmap.compress(Bitmap.CompressFormat.JPEG, quality, stream)
        return stream.toByteArray()
    }

    /**
     * Decode base64 string to float array (RGB HWC format)
     */
    private fun base64ToFloatArray(base64Str: String): FloatArray {
        val bytes = Base64.decode(base64Str, Base64.DEFAULT)
        val buffer = java.nio.ByteBuffer.wrap(bytes)
        buffer.order(ByteOrder.LITTLE_ENDIAN)
        val floats = FloatArray(bytes.size / 4)
        buffer.asFloatBuffer().get(floats)
        return floats
    }

    /**
     * Run inference on remote server
     * Returns HDR output as float array
     * 
     * Server sorts images by exposure internally, so order doesn't matter on client side
     */
    fun runRemote(
        bitmaps: List<Bitmap>,
        exposures: List<Float>,
        modelName: String,
        serverUrl: String,
    ): InferenceResult {
        require(bitmaps.size == 3) { "Exactly 3 images required" }
        require(exposures.size == 3) { "Exactly 3 exposure values required" }
        require(client != null) { "Engine not initialized" }

        val t0 = System.currentTimeMillis()

        // Build multipart form
        val builder = MultipartBody.Builder()
            .setType(MultipartBody.FORM)

        // Add images as JPEG
        for (i in 0..2) {
            val jpegData = bitmapToJpeg(bitmaps[i])
            builder.addFormDataPart(
                "image${i + 1}",
                "image${i + 1}.jpg",
                okhttp3.RequestBody.create("image/jpeg".toMediaType(), jpegData)
            )
        }

        // Add exposure values (server will sort them internally)
        for (i in 0..2) {
            builder.addFormDataPart("exp${i + 1}", exposures[i].toString())
        }

        // Add model name (defaults to "depths444" on server)
        builder.addFormDataPart("model_name", modelName)

        val requestBody = builder.build()

        // Send POST request to /infer
        val request = Request.Builder()
            .url(serverUrl.trimEnd('/') + "/infer")
            .post(requestBody)
            .build()

        val response = client!!.newCall(request).execute()

        if (!response.isSuccessful) {
            throw Exception("Server error: ${response.code} - ${response.message}")
        }

        val responseBody = response.body?.string() ?: throw Exception("Empty response")
        val gson = Gson()
        val result = gson.fromJson(responseBody, RemoteInferenceResponse::class.java)

        if (result.status != "success") {
            throw Exception("Processing error: ${result.error ?: "Unknown error"}")
        }

        // Decode result - server returns RGB float32
        val rgbOutput = base64ToFloatArray(result.hdr_output ?: "")
        val h = bitmaps[0].height
        val w = bitmaps[0].width
        val ms = System.currentTimeMillis() - t0

        return InferenceResult(rgbOutput, h, w, ms)
    }

    fun runRemotePatch(
        bitmaps: List<Bitmap>,
        exposures: List<Float>,
        modelName: String,
        serverUrl: String,
        patchSize: Int = 256,
        overlap: Int = 32,
        onProgress: (Float) -> Unit = {},
    ): InferenceResult {
        require(bitmaps.size == 3) { "Exactly 3 images required" }
        require(exposures.size == 3) { "Exactly 3 exposure values required" }
        require(patchSize > overlap) { "Patch size must be larger than overlap" }

        val h = bitmaps[0].height
        val w = bitmaps[0].width
        val pH = ((h + patchSize - 1) / patchSize) * patchSize
        val pW = ((w + patchSize - 1) / patchSize) * patchSize
        val padTop = (pH - h) / 2
        val padLeft = (pW - w) / 2
        val padded = bitmaps.map { padBitmap(it, pW, pH, padLeft, padTop) }
        val coords = createPatchCoords(pH, pW, patchSize, overlap)
        val outputPatches = mutableListOf<Triple<FloatArray, Int, Int>>()

        val t0 = System.currentTimeMillis()
        coords.forEachIndexed { index, coord ->
            val patchBitmaps = padded.map {
                Bitmap.createBitmap(it, coord.x, coord.y, patchSize, patchSize)
            }
            val result = runRemote(patchBitmaps, exposures, modelName, serverUrl)
            outputPatches += Triple(result.hdrData, coord.y, coord.x)
            onProgress(0.1f + 0.85f * (index + 1) / coords.size)
        }

        val stitched = stitchPatches(outputPatches, pH, pW, patchSize, overlap)
        val unpadded = unpadHwc(stitched, pH, pW, 3, padTop, pH - h - padTop, padLeft, pW - w - padLeft)
        val ms = System.currentTimeMillis() - t0
        onProgress(1f)

        return InferenceResult(unpadded, h, w, ms)
    }

    private fun padBitmap(bitmap: Bitmap, targetW: Int, targetH: Int, left: Int, top: Int): Bitmap {
        val out = Bitmap.createBitmap(targetW, targetH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        canvas.drawColor(Color.BLACK)
        canvas.drawBitmap(bitmap, left.toFloat(), top.toFloat(), null)
        return out
    }

    private fun createPatchCoords(h: Int, w: Int, patchSize: Int, overlap: Int): List<PatchCoord> {
        val stride = patchSize - overlap
        val coords = mutableListOf<PatchCoord>()
        var y = 0

        while (y + patchSize <= h) {
            var x = 0
            while (x + patchSize <= w) {
                coords += PatchCoord(y, x)
                x += stride
            }
            if ((coords.lastOrNull()?.x ?: -1) != w - patchSize) {
                coords += PatchCoord(y, w - patchSize)
            }
            y += stride
        }

        if ((coords.lastOrNull()?.y ?: -1) != h - patchSize) {
            val ys = h - patchSize
            var x = 0
            while (x + patchSize <= w) {
                coords += PatchCoord(ys, x)
                x += stride
            }
            if ((coords.lastOrNull()?.x ?: -1) != w - patchSize) {
                coords += PatchCoord(ys, w - patchSize)
            }
        }

        return coords.distinct()
    }

    private fun cosine(i: Int, overlap: Int): Float {
        if (overlap <= 0) return 1f
        val t = i.toFloat() / overlap
        return (0.5f - 0.5f * kotlin.math.cos(Math.PI.toFloat() * t)).coerceIn(0f, 1f)
    }

    private fun stitchPatches(
        patches: List<Triple<FloatArray, Int, Int>>,
        h: Int,
        w: Int,
        patchSize: Int,
        overlap: Int,
    ): FloatArray {
        val output = FloatArray(h * w * 3)
        val weightMap = FloatArray(h * w)

        for ((patch, py, px) in patches) {
            for (dy in 0 until patchSize) for (dx in 0 until patchSize) {
                val wy = when {
                    dy < overlap && py > 0 -> cosine(dy, overlap)
                    dy >= patchSize - overlap && py + patchSize < h -> cosine(patchSize - 1 - dy, overlap)
                    else -> 1f
                }
                val wx = when {
                    dx < overlap && px > 0 -> cosine(dx, overlap)
                    dx >= patchSize - overlap && px + patchSize < w -> cosine(patchSize - 1 - dx, overlap)
                    else -> 1f
                }
                val weight = wy * wx
                val gi = (py + dy) * w + (px + dx)
                weightMap[gi] += weight
                for (ch in 0 until 3) {
                    output[gi * 3 + ch] += patch[(dy * patchSize + dx) * 3 + ch] * weight
                }
            }
        }

        for (i in 0 until h * w) {
            val weight = weightMap[i].coerceAtLeast(1e-8f)
            for (ch in 0 until 3) output[i * 3 + ch] /= weight
        }

        return output
    }

    private fun unpadHwc(
        arr: FloatArray,
        h: Int,
        w: Int,
        c: Int,
        top: Int,
        bottom: Int,
        left: Int,
        right: Int,
    ): FloatArray {
        val outH = h - top - bottom
        val outW = w - left - right
        val out = FloatArray(outH * outW * c)

        for (y in 0 until outH) {
            for (x in 0 until outW) {
                val src = ((y + top) * w + (x + left)) * c
                val dst = (y * outW + x) * c
                for (ch in 0 until c) out[dst + ch] = arr[src + ch]
            }
        }

        return out
    }

    override fun close() {
        client?.dispatcher?.executorService?.shutdown()
        client = null
    }
}
