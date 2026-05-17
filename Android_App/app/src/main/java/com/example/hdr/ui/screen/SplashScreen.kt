package com.example.hdr.ui.screen

import android.os.Build
import androidx.compose.animation.core.EaseInOutSine
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.size
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.hdr.ui.theme.ElectricBlue
import com.example.hdr.ui.theme.GradientDeep
import com.example.hdr.ui.theme.GradientNavy
import com.example.hdr.ui.theme.TextMed
import com.google.accompanist.permissions.ExperimentalPermissionsApi
import com.google.accompanist.permissions.isGranted
import com.google.accompanist.permissions.rememberPermissionState
import kotlinx.coroutines.delay

@OptIn(ExperimentalPermissionsApi::class)
@Composable
fun SplashScreen(onFinished: () -> Unit) {
    val permissionName = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU)
        android.Manifest.permission.READ_MEDIA_IMAGES
    else
        android.Manifest.permission.READ_EXTERNAL_STORAGE

    val permissionState = rememberPermissionState(permissionName)

    // Ambient glow pulse
    val infiniteTransition = rememberInfiniteTransition(label = "splash_glow")
    val glowAlpha by infiniteTransition.animateFloat(
        initialValue = 0.25f,
        targetValue  = 0.85f,
        label        = "glow_alpha",
        animationSpec = infiniteRepeatable(
            animation  = tween(1_600, easing = EaseInOutSine),
            repeatMode = RepeatMode.Reverse,
        ),
    )
    val ringRotation by infiniteTransition.animateFloat(
        initialValue  = 0f,
        targetValue   = 360f,
        label         = "ring_rotation",
        animationSpec = infiniteRepeatable(
            animation = tween(8_000, easing = LinearEasing),
        ),
    )

    var contentAlpha by remember { mutableFloatStateOf(0f) }
    val animatedAlpha by animateFloatAsState(
        targetValue   = contentAlpha,
        label         = "content_alpha",
        animationSpec = tween(900),
    )

    LaunchedEffect(Unit) {
        contentAlpha = 1f
        delay(1_900L)
        if (!permissionState.status.isGranted) {
            permissionState.launchPermissionRequest()
            delay(400L)
        }
        onFinished()
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(
                Brush.radialGradient(
                    colors  = listOf(GradientNavy, GradientDeep, GradientDeep),
                    radius  = 1200f,
                )
            ),
        contentAlignment = Alignment.Center,
    ) {
        // Outer ambient glow
        Box(
            modifier = Modifier
                .size(320.dp)
                .background(
                    Brush.radialGradient(
                        colors = listOf(
                            ElectricBlue.copy(alpha = glowAlpha * 0.18f),
                            ElectricBlue.copy(alpha = 0f),
                        )
                    )
                )
        )

        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            modifier = Modifier.alpha(animatedAlpha),
        ) {
            Text(
                text         = "HDR",
                fontSize     = 80.sp,
                fontWeight   = FontWeight.Bold,
                color        = ElectricBlue,
                letterSpacing = 10.sp,
            )
            Spacer(modifier = Modifier.height(10.dp))
            Text(
                text         = "AI·Powered HDR Converter",
                style        = MaterialTheme.typography.bodyMedium,
                color        = TextMed,
                letterSpacing = 3.sp,
            )
        }
    }
}
