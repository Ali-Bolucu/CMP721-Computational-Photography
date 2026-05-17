package com.example.hdr.ui.navigation

import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.runtime.Composable
import androidx.navigation.NavHostController
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import com.example.hdr.data.repository.HdrRepository
import com.example.hdr.ui.screen.ExposureInputScreen
import com.example.hdr.ui.screen.HistoryScreen
import com.example.hdr.ui.screen.HomeScreen
import com.example.hdr.ui.screen.PreviewScreen
import com.example.hdr.ui.screen.ProcessingScreen
import com.example.hdr.ui.screen.ResultScreen
import com.example.hdr.ui.screen.SettingsScreen
import com.example.hdr.ui.screen.SplashScreen
import com.example.hdr.ui.viewmodel.AppViewModel
import com.example.hdr.ui.viewmodel.HistoryViewModel
import com.example.hdr.ui.viewmodel.ProcessingViewModel
import com.example.hdr.ui.viewmodel.SettingsViewModel

@Composable
fun NavGraph(
    navController:       NavHostController,
    appViewModel:        AppViewModel,
    historyViewModel:    HistoryViewModel,
    settingsViewModel:   SettingsViewModel,
    processingViewModel: ProcessingViewModel,
    repository:          HdrRepository,
) {
    NavHost(
        navController    = navController,
        startDestination = Screen.Splash.route,
        enterTransition  = { fadeIn(tween(280)) + slideInHorizontally(tween(280)) { it / 5 } },
        exitTransition   = { fadeOut(tween(200)) },
        popEnterTransition  = { fadeIn(tween(280)) + slideInHorizontally(tween(280)) { -it / 5 } },
        popExitTransition   = { fadeOut(tween(200)) + slideOutHorizontally(tween(280)) { it / 5 } },
    ) {
        composable(Screen.Splash.route) {
            SplashScreen(
                onFinished = {
                    navController.navigate(Screen.Home.route) {
                        popUpTo(Screen.Splash.route) { inclusive = true }
                    }
                }
            )
        }

        composable(Screen.Home.route) {
            HomeScreen(
                onSelectFromGallery = { navController.navigate(Screen.Preview.route) },
                onHistoryClick      = { navController.navigate(Screen.History.route) },
                onSettingsClick     = { navController.navigate(Screen.Settings.route) },
                appViewModel        = appViewModel,
            )
        }

        // Preview → seçilen görselleri göster, 3 olunca ExposureInput'a geç
        composable(Screen.Preview.route) {
            PreviewScreen(
                appViewModel = appViewModel,
                onBack       = { navController.popBackStack() },
                onConfirm    = {
                    navController.navigate(Screen.ExposureInput.route) {
                        popUpTo(Screen.Preview.route) { inclusive = true }
                    }
                },
            )
        }

        // Exposure değerlerini kullanıcıdan al
        composable(Screen.ExposureInput.route) {
            ExposureInputScreen(
                appViewModel = appViewModel,
                onBack       = { navController.popBackStack() },
                onConfirm    = {
                    processingViewModel.reset()
                    navController.navigate(Screen.Processing.route) {
                        popUpTo(Screen.ExposureInput.route) { inclusive = true }
                    }
                },
            )
        }

        composable(Screen.Processing.route) {
            ProcessingScreen(
                appViewModel        = appViewModel,
                processingViewModel = processingViewModel,
                settingsViewModel   = settingsViewModel,
                repository          = repository,
                onSuccess = { output ->
                    appViewModel.setResultUri(output.jpegUri)
                    appViewModel.setHdrResultUri(output.hdrUri)
                    navController.navigate(Screen.Result.route) {
                        popUpTo(Screen.Processing.route) { inclusive = true }
                    }
                },
                onError = {
                    navController.popBackStack(Screen.Home.route, inclusive = false)
                },
            )
        }

        composable(Screen.Result.route) {
            ResultScreen(
                appViewModel = appViewModel,
                repository   = repository,
                onNewHdr     = {
                    appViewModel.reset()
                    navController.navigate(Screen.Home.route) {
                        popUpTo(Screen.Home.route) { inclusive = true }
                    }
                },
            )
        }

        composable(Screen.History.route) {
            HistoryScreen(
                viewModel = historyViewModel,
                onBack    = { navController.popBackStack() },
            )
        }

        composable(Screen.Settings.route) {
            SettingsScreen(
                viewModel = settingsViewModel,
                onBack    = { navController.popBackStack() },
            )
        }
    }
}
