package com.example.hdr

import android.app.Application
import com.example.hdr.data.db.HdrDatabase

class HdrApplication : Application() {
    /** Lazily-initialized Room database singleton. */
    val database: HdrDatabase by lazy {
        HdrDatabase.getInstance(this)
    }
}
