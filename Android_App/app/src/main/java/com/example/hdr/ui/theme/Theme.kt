package com.example.hdr.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val HdrDarkColorScheme = darkColorScheme(
    primary              = ElectricBlue,
    onPrimary            = DarkBackground,
    primaryContainer     = ElectricBlueDark,
    onPrimaryContainer   = ElectricBlueBright,
    secondary            = HdrAmber,
    onSecondary          = DarkBackground,
    secondaryContainer   = Color(0xFF3D2800),
    onSecondaryContainer = HdrAmberLight,
    tertiary             = SoftPurple,
    onTertiary           = DarkBackground,
    background           = DarkBackground,
    onBackground         = TextHigh,
    surface              = DarkSurface,
    onSurface            = TextHigh,
    surfaceVariant       = DarkSurfaceVariant,
    onSurfaceVariant     = TextMed,
    outline              = CardBorder,
    error                = ErrorRed,
    onError              = Color.White,
)

@Composable
fun HDRTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = HdrDarkColorScheme,
        typography  = Typography,
        content     = content,
    )
}