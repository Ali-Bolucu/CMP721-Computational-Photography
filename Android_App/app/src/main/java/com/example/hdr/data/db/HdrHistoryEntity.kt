package com.example.hdr.data.db

import androidx.room.Entity
import androidx.room.PrimaryKey

/**
 * Represents a processed HDR image stored in the app's history.
 *
 * @param filePath        MediaStore URI string of the saved JPEG output.
 * @param hdrFilePath     MediaStore URI string of the saved HDR output (may be empty).
 * @param createdAt       Unix epoch millis when the HDR was created.
 * @param inputCount      Number of source images used for this HDR.
 * @param modelName       Display name of the ONNX model used (e.g. "Mobile D333-E30-H2").
 * @param inferenceMode   "SINGLE", "PATCH", "REMOTE", or "REMOTE_PATCH".
 * @param patchSize       Patch size used (0 if single mode).
 * @param processingTimeMs Total processing time in milliseconds.
 * @param inputScale      Scale factor label used (e.g. "FULL", "SCALE_50").
 */
@Entity(tableName = "hdr_history")
data class HdrHistoryEntity(
    @PrimaryKey(autoGenerate = true)
    val id:                Int    = 0,
    val filePath:          String,
    val hdrFilePath:       String = "",
    val createdAt:         Long,
    val inputCount:        Int,
    val modelName:         String = "",
    val inferenceMode:     String = "",
    val patchSize:         Int    = 0,
    val processingTimeMs:  Long   = 0L,
    val inputScale:        String = "FULL",
)
