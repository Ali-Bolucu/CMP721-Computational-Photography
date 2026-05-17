package com.example.hdr.data.db

import androidx.room.Dao
import androidx.room.Delete
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

@Dao
interface HdrHistoryDao {

    @Query("SELECT * FROM hdr_history ORDER BY createdAt DESC")
    fun getAllFlow(): Flow<List<HdrHistoryEntity>>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insert(entity: HdrHistoryEntity)

    @Delete
    suspend fun delete(entity: HdrHistoryEntity)

    @Query("DELETE FROM hdr_history WHERE id = :id")
    suspend fun deleteById(id: Int)
}
