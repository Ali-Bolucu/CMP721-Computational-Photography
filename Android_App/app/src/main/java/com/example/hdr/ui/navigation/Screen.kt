package com.example.hdr.ui.navigation

sealed class Screen(val route: String) {
    object Splash        : Screen("splash")
    object Home          : Screen("home")
    object Preview       : Screen("preview")
    object ExposureInput : Screen("exposure_input")
    object Processing    : Screen("processing")
    object Result        : Screen("result")
    object History       : Screen("history")
    object Settings      : Screen("settings")
}
