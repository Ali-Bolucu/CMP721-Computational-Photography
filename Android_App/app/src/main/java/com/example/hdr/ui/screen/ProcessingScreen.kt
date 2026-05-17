package com.example.hdr.ui.screen

import android.graphics.Bitmap
import android.net.Uri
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
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.hdr.data.repository.HdrRepository
import com.example.hdr.domain.HdrOutput
import com.example.hdr.ui.theme.DarkBackground
import com.example.hdr.ui.theme.ElectricBlue
import com.example.hdr.ui.theme.ElectricBlueGlow
import com.example.hdr.ui.theme.ErrorRed
import com.example.hdr.ui.theme.GradientDeep
import com.example.hdr.ui.theme.GradientNavy
import com.example.hdr.ui.theme.HdrAmber
import com.example.hdr.ui.theme.TextHigh
import com.example.hdr.ui.theme.TextMed
import com.example.hdr.ui.viewmodel.AppViewModel
import com.example.hdr.ui.viewmodel.ProcessingViewModel
import com.example.hdr.ui.viewmodel.SettingsViewModel
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream

@Composable
fun ProcessingScreen(
    appViewModel:        AppViewModel,
    processingViewModel: ProcessingViewModel,
    settingsViewModel:   SettingsViewModel,
    repository:          HdrRepository,
    onSuccess:           (HdrOutput) -> Unit,
    onError:             () -> Unit,
) {
    val context      = LocalContext.current
    val selectedUris by appViewModel.selectedUris.collectAsState()
    val exposures    by appViewModel.exposureValues.collectAsState()
    val settings     by settingsViewModel.settings.collectAsState()
    val state        by processingViewModel.state.collectAsState()
    val progress     by processingViewModel.progress.collectAsState()

    // Inference'ı bir kere başlat
    LaunchedEffect(Unit) {
        processingViewModel.process(
            context      = context,
            inputUris    = selectedUris,
            exposures    = exposures,
            model        = settings.selectedModel,
            mode         = settings.inferenceMode,
            patchSize    = settings.patchSize,
            inputScale   = settings.inputScale,
            saveHdrFile  = { bytes ->
                repository.saveHdrFile(ByteArrayInputStream(bytes))
            },
            saveJpegFile = { bitmap ->
                val baos = ByteArrayOutputStream()
                bitmap.compress(Bitmap.CompressFormat.JPEG, 92, baos)
                repository.saveToGallery(ByteArrayInputStream(baos.toByteArray()))
            },
            remoteServerUrl = settings.remoteServerUrl,
            remoteTimeout   = settings.remoteTimeout,
        )
    }

    LaunchedEffect(state) {
        when (val s = state) {
            is ProcessingViewModel.ProcessingState.Success -> onSuccess(s.output)
            else -> Unit
        }
    }

    // Animations
    val infiniteTransition = rememberInfiniteTransition(label = "processing")
    val rotation by infiniteTransition.animateFloat(
        initialValue  = 0f, targetValue = 360f, label = "ring_rotation",
        animationSpec = infiniteRepeatable(tween(2_200, easing = LinearEasing)),
    )
    val pulse by infiniteTransition.animateFloat(
        initialValue  = 0.88f, targetValue = 1.12f, label = "pulse",
        animationSpec = infiniteRepeatable(tween(900, easing = EaseInOutSine), RepeatMode.Reverse),
    )
    val amberShift by infiniteTransition.animateFloat(
        initialValue  = 0f, targetValue = 360f, label = "amber_shift",
        animationSpec = infiniteRepeatable(tween(3_500, easing = LinearEasing)),
    )
    val animatedProgress by animateFloatAsState(
        targetValue = progress, animationSpec = tween(300), label = "progress"
    )

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Brush.radialGradient(colors = listOf(GradientNavy, GradientDeep, DarkBackground))),
        contentAlignment = Alignment.Center,
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {

            // ── Animated ring cluster ─────────────────────────────────────
            Box(contentAlignment = Alignment.Center) {
                Box(modifier = Modifier.size(200.dp).rotate(-amberShift * 0.6f).drawBehind {
                    drawCircle(color = HdrAmber.copy(alpha = 0.18f),
                        radius = size.minDimension / 2, style = Stroke(width = 1.5.dp.toPx())) })
                Box(modifier = Modifier.size(160.dp).rotate(-rotation * 0.7f).drawBehind {
                    drawCircle(color = ElectricBlue.copy(alpha = 0.28f),
                        radius = size.minDimension / 2, style = Stroke(width = 2.dp.toPx())) })
                Box(modifier = Modifier.size(120.dp).scale(pulse).rotate(rotation).drawBehind {
                    drawCircle(color = ElectricBlue.copy(alpha = 0.55f),
                        radius = size.minDimension / 2, style = Stroke(width = 2.5.dp.toPx())) })
                Box(modifier = Modifier.size(80.dp).background(ElectricBlueGlow, CircleShape),
                    contentAlignment = Alignment.Center) {
                    Text("HDR", color = ElectricBlue, fontWeight = FontWeight.Bold,
                        style = MaterialTheme.typography.titleMedium)
                }
            }

            Spacer(modifier = Modifier.height(40.dp))

            Text(
                text       = "HDR İşleniyor",
                style      = MaterialTheme.typography.headlineSmall,
                color      = TextHigh,
                fontWeight = FontWeight.SemiBold,
            )

            Spacer(modifier = Modifier.height(8.dp))
            AnimatedProcessingDots()
            Spacer(modifier = Modifier.height(8.dp))

            // Model ve mod bilgisi
            Text(
                text  = "${settings.selectedModel.displayName}  ·  ${settings.inferenceMode.name}",
                style = MaterialTheme.typography.labelMedium,
                color = ElectricBlue,
            )

            // ── Progress bar (patch modunda anlamlı) ─────────────────────
            if (progress > 0f) {
                Spacer(modifier = Modifier.height(20.dp))
                Column(
                    modifier = Modifier.padding(horizontal = 32.dp).fillMaxWidth(),
                    horizontalAlignment = Alignment.CenterHorizontally,
                ) {
                    LinearProgressIndicator(
                        progress           = { animatedProgress },
                        modifier           = Modifier.fillMaxWidth().height(6.dp).clip(RoundedCornerShape(3.dp)),
                        color              = ElectricBlue,
                        trackColor         = ElectricBlueGlow,
                        strokeCap          = StrokeCap.Round,
                    )
                    Spacer(modifier = Modifier.height(6.dp))
                    Text(
                        text  = "${(animatedProgress * 100).toInt()}%",
                        style = MaterialTheme.typography.labelSmall,
                        color = TextMed,
                    )
                }
            }

            // ── Error state ───────────────────────────────────────────────
            if (state is ProcessingViewModel.ProcessingState.Error) {
                val errMsg = (state as ProcessingViewModel.ProcessingState.Error).message
                Spacer(modifier = Modifier.height(24.dp))
                Text(errMsg, color = ErrorRed, style = MaterialTheme.typography.bodyMedium,
                    modifier = Modifier.padding(horizontal = 24.dp))
                Spacer(modifier = Modifier.height(10.dp))
                TextButton(onClick = onError) {
                    Text("Geri Dön", color = ElectricBlue)
                }
            }
        }
    }
}

@Composable
private fun AnimatedProcessingDots() {
    val infiniteTransition = rememberInfiniteTransition(label = "dots")
    val dotProgress by infiniteTransition.animateFloat(
        initialValue  = 0f, targetValue = 3f, label = "dot_progress",
        animationSpec = infiniteRepeatable(tween(1_200, easing = LinearEasing)),
    )
    Text(
        text  = "Lütfen bekleyin${"." .repeat(dotProgress.toInt() + 1)}",
        style = MaterialTheme.typography.bodyMedium,
        color = TextMed,
    )
}
