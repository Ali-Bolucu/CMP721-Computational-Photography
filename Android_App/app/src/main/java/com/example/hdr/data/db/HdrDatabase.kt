package com.example.hdr.data.db

import android.content.Context
import androidx.room.Database
import androidx.room.Room
import androidx.room.RoomDatabase
import androidx.room.migration.Migration
import androidx.sqlite.db.SupportSQLiteDatabase

@Database(
    entities     = [HdrHistoryEntity::class],
    version      = 2,
    exportSchema = true,
)
abstract class HdrDatabase : RoomDatabase() {

    abstract fun hdrHistoryDao(): HdrHistoryDao

    companion object {
        @Volatile
        private var INSTANCE: HdrDatabase? = null

        /** v1→v2: adds hdrFilePath, modelName, inferenceMode, patchSize, processingTimeMs, inputScale */
        private val MIGRATION_1_2 = object : Migration(1, 2) {
            override fun migrate(db: SupportSQLiteDatabase) {
                db.execSQL("ALTER TABLE hdr_history ADD COLUMN hdrFilePath TEXT NOT NULL DEFAULT ''")
                db.execSQL("ALTER TABLE hdr_history ADD COLUMN modelName TEXT NOT NULL DEFAULT ''")
                db.execSQL("ALTER TABLE hdr_history ADD COLUMN inferenceMode TEXT NOT NULL DEFAULT ''")
                db.execSQL("ALTER TABLE hdr_history ADD COLUMN patchSize INTEGER NOT NULL DEFAULT 0")
                db.execSQL("ALTER TABLE hdr_history ADD COLUMN processingTimeMs INTEGER NOT NULL DEFAULT 0")
                db.execSQL("ALTER TABLE hdr_history ADD COLUMN inputScale TEXT NOT NULL DEFAULT 'FULL'")
            }
        }

        fun getInstance(context: Context): HdrDatabase =
            INSTANCE ?: synchronized(this) {
                INSTANCE ?: Room.databaseBuilder(
                    context.applicationContext,
                    HdrDatabase::class.java,
                    "hdr_database",
                )
                    .addMigrations(MIGRATION_1_2)
                    .build()
                    .also { INSTANCE = it }
            }
    }
}
