package com.example.hdr

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import androidx.navigation.compose.rememberNavController
import com.example.hdr.data.preferences.UserPreferences
import com.example.hdr.data.repository.HdrRepository
import com.example.hdr.ui.navigation.NavGraph
import com.example.hdr.ui.theme.HDRTheme
import com.example.hdr.ui.viewmodel.AppViewModel
import com.example.hdr.ui.viewmodel.HistoryViewModel
import com.example.hdr.ui.viewmodel.ProcessingViewModel
import com.example.hdr.ui.viewmodel.SettingsViewModel

class MainActivity : ComponentActivity() {

    private val app: HdrApplication get() = application as HdrApplication
    private val repository  by lazy { HdrRepository(this, app.database) }
    private val preferences by lazy { UserPreferences(this) }

    private val appViewModel:        AppViewModel        by viewModels()
    private val processingViewModel: ProcessingViewModel by viewModels()
    private val historyViewModel:    HistoryViewModel    by viewModels {
        viewModelFactory { initializer { HistoryViewModel(repository) } }
    }
    private val settingsViewModel: SettingsViewModel by viewModels {
        viewModelFactory { initializer { SettingsViewModel(preferences) } }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            HDRTheme {
                val navController = rememberNavController()
                NavGraph(
                    navController       = navController,
                    appViewModel        = appViewModel,
                    historyViewModel    = historyViewModel,
                    settingsViewModel   = settingsViewModel,
                    processingViewModel = processingViewModel,
                    repository          = repository,
                )
            }
        }
    }
}