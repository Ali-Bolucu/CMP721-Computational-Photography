package com.example.hdr.data.repository

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import com.example.hdr.data.db.HdrDatabase
import com.example.hdr.data.db.HdrHistoryEntity
import kotlinx.coroutines.flow.Flow
import java.io.InputStream

class HdrRepository(
    private val context: Context,
    private val database: HdrDatabase,
) {
    private val dao = database.hdrHistoryDao()

    /** Live stream of all HDR history entries, newest first. */
    val historyFlow: Flow<List<HdrHistoryEntity>> = dao.getAllFlow()

    /** Persist a new HDR entry to the local database. */
    suspend fun addToHistory(
        jpegUriStr:       String,
        hdrUriStr:        String = "",
        inputCount:       Int,
        modelName:        String = "",
        inferenceMode:    String = "",
        patchSize:        Int    = 0,
        processingTimeMs: Long   = 0L,
        inputScale:       String = "FULL",
    ) {
        dao.insert(
            HdrHistoryEntity(
                filePath         = jpegUriStr,
                hdrFilePath      = hdrUriStr,
                createdAt        = System.currentTimeMillis(),
                inputCount       = inputCount,
                modelName        = modelName,
                inferenceMode    = inferenceMode,
                patchSize        = patchSize,
                processingTimeMs = processingTimeMs,
                inputScale       = inputScale,
            )
        )
    }

    /** Remove one history entry from the database. */
    suspend fun deleteFromHistory(entity: HdrHistoryEntity) {
        dao.delete(entity)
    }

    /**
     * Copies [inputStream] bytes into the device Gallery via MediaStore as JPEG.
     *
     * On Android 10+ (API 29+) uses scoped storage.
     * On API 24–28 uses legacy external storage (requires WRITE_EXTERNAL_STORAGE).
     *
     * @return Saved content [Uri] on success, or `null` on failure.
     */
    fun saveToGallery(
        inputStream: InputStream,
        mimeType: String = "image/jpeg",
    ): Uri? {
        val fileName = "HDR_${System.currentTimeMillis()}.jpg"
        return saveToMediaStore(inputStream, fileName, mimeType, "image/jpeg",
            Environment.DIRECTORY_PICTURES + "/HDR Studio")
    }

    /**
     * Saves raw HDR bytes (.hdr Radiance format) to the Pictures/HDR Studio folder.
     *
     * Android MediaStore does not natively recognise .hdr, so we use
     * mimeType = "application/octet-stream" to store it as a binary file.
     *
     * @return Saved content [Uri] on success, or `null` on failure.
     */
    fun saveHdrFile(inputStream: InputStream): Uri? {
        val fileName = "HDR_${System.currentTimeMillis()}.hdr"
        // On Q+ store in Downloads so file managers can open it easily.
        // On older APIs fall back to Pictures.
        val relPath = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q)
            Environment.DIRECTORY_DOWNLOADS + "/HDR Studio"
        else
            Environment.DIRECTORY_PICTURES + "/HDR Studio"
        return saveToMediaStore(inputStream, fileName, "application/octet-stream",
            "application/octet-stream", relPath)
    }

    // ── Internal helper ───────────────────────────────────────────────────────
    private fun saveToMediaStore(
        inputStream: InputStream,
        fileName:    String,
        mimeType:    String,
        @Suppress("UNUSED_PARAMETER") mime2: String,
        relPath:     String,
    ): Uri? {
        val contentValues = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
            put(MediaStore.MediaColumns.MIME_TYPE, mimeType)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.MediaColumns.RELATIVE_PATH, relPath)
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
        }

        val collectionUri = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            if (mimeType == "application/octet-stream")
                MediaStore.Downloads.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
            else
                MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        } else {
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI
        }

        val itemUri = context.contentResolver.insert(collectionUri, contentValues)
            ?: return null

        return try {
            context.contentResolver.openOutputStream(itemUri)?.use { output ->
                inputStream.copyTo(output)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                contentValues.clear()
                contentValues.put(MediaStore.MediaColumns.IS_PENDING, 0)
                context.contentResolver.update(itemUri, contentValues, null, null)
            }
            itemUri
        } catch (e: Exception) {
            context.contentResolver.delete(itemUri, null, null)
            null
        }
    }
}
