package dev.ashik.sift.ui.components

import android.content.Context
import android.graphics.BitmapFactory
import android.net.Uri
import android.telephony.PhoneNumberUtils
import android.text.format.DateUtils
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Person
import androidx.compose.material.icons.materialIcon
import androidx.compose.material.icons.materialPath
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import dev.ashik.sift.R
import dev.ashik.sift.SiftApp
import dev.ashik.sift.di.AppGraph
import dev.ashik.sift.ui.conversations.SearchText
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.util.Calendar
import java.util.Locale

@Composable
fun rememberGraph(): AppGraph = (LocalContext.current.applicationContext as SiftApp).graph

/** Material's "filter list" icon, which the core icon set doesn't include. */
val FilterListIcon: ImageVector by lazy {
    materialIcon(name = "Filled.FilterList") {
        materialPath {
            moveTo(10f, 18f); horizontalLineToRelative(4f); verticalLineToRelative(-2f); horizontalLineToRelative(-4f); close()
            moveTo(3f, 6f); verticalLineToRelative(2f); horizontalLineToRelative(18f); verticalLineToRelative(-2f); close()
            moveTo(6f, 13f); horizontalLineToRelative(12f); verticalLineToRelative(-2f); horizontalLineToRelative(-12f); close()
        }
    }
}

/** Material's "notifications off" icon, which the core icon set doesn't include. */
private val NotificationsOffIcon: ImageVector by lazy {
    materialIcon(name = "Filled.NotificationsOff") {
        materialPath {
            moveTo(20f, 18.69f); lineTo(7.84f, 6.14f); lineTo(5.27f, 3.49f); lineTo(4f, 4.76f)
            lineToRelative(2.8f, 2.8f); verticalLineToRelative(0.01f)
            curveToRelative(-0.52f, 0.99f, -0.8f, 2.16f, -0.8f, 3.42f); verticalLineToRelative(5f)
            lineToRelative(-2f, 2f); verticalLineToRelative(1f); horizontalLineToRelative(13.73f)
            lineToRelative(2f, 2f); lineTo(21f, 19.72f); lineToRelative(-1f, -1.03f); close()
            moveTo(12f, 22f); curveToRelative(1.11f, 0f, 2f, -0.89f, 2f, -2f); horizontalLineToRelative(-4f)
            curveToRelative(0f, 1.11f, 0.89f, 2f, 2f, 2f); close()
            moveTo(18f, 14.68f); lineTo(18f, 11f); curveToRelative(0f, -3.08f, -1.64f, -5.64f, -4.5f, -6.32f)
            lineTo(13.5f, 4f); curveToRelative(0f, -0.83f, -0.67f, -1.5f, -1.5f, -1.5f)
            reflectiveCurveToRelative(-1.5f, 0.67f, -1.5f, 1.5f); verticalLineToRelative(0.68f)
            curveToRelative(-0.15f, 0.03f, -0.29f, 0.08f, -0.42f, 0.12f); curveToRelative(-0.1f, 0.03f, -0.2f, 0.07f, -0.3f, 0.11f)
            horizontalLineToRelative(-0.01f); curveToRelative(-0.01f, 0f, -0.01f, 0f, -0.02f, 0.01f)
            curveToRelative(-0.23f, 0.09f, -0.46f, 0.2f, -0.68f, 0.31f); curveToRelative(0f, 0f, -0.01f, 0f, -0.01f, 0.01f)
            lineTo(18f, 14.68f); close()
        }
    }
}

/** Marks a conversation muted in the tab it's shown in. */
@Composable
fun MutedIcon(modifier: Modifier = Modifier) {
    Icon(
        NotificationsOffIcon, stringResource(R.string.muted),
        modifier = modifier.size(16.dp), tint = MaterialTheme.colorScheme.onSurfaceVariant,
    )
}

/** [text] with each match of the search [query] highlighted (see [SearchText]). */
@Composable
fun highlighted(text: String, query: String?): AnnotatedString {
    val style = SpanStyle(background = MaterialTheme.colorScheme.tertiaryContainer, color = MaterialTheme.colorScheme.onTertiaryContainer)
    return remember(text, query, style) {
        val ranges = SearchText.ranges(text, query)
        if (ranges.isEmpty()) {
            AnnotatedString(text)
        } else {
            buildAnnotatedString {
                append(text)
                ranges.forEach { addStyle(style, it.first, it.last + 1) }
            }
        }
    }
}

fun displayAddress(address: String): String =
    PhoneNumberUtils.formatNumber(address, Locale.getDefault().country.ifEmpty { "US" }) ?: address

/** "3:41 PM" today, "Tue" this week, "Oct 3" this year, else "10/3/24". */
fun shortTime(context: Context, ts: Long, now: Long = System.currentTimeMillis()): String {
    val flags = when {
        DateUtils.isToday(ts) -> DateUtils.FORMAT_SHOW_TIME
        now - ts < 6 * DateUtils.DAY_IN_MILLIS -> DateUtils.FORMAT_SHOW_WEEKDAY or DateUtils.FORMAT_ABBREV_WEEKDAY
        sameYear(ts, now) -> DateUtils.FORMAT_SHOW_DATE or DateUtils.FORMAT_NO_YEAR or DateUtils.FORMAT_ABBREV_MONTH
        else -> DateUtils.FORMAT_SHOW_DATE or DateUtils.FORMAT_NUMERIC_DATE
    }
    return DateUtils.formatDateTime(context, ts, flags)
}

fun dayHeader(context: Context, ts: Long): String = DateUtils.formatDateTime(
    context, ts,
    DateUtils.FORMAT_SHOW_DATE or DateUtils.FORMAT_SHOW_WEEKDAY or DateUtils.FORMAT_ABBREV_MONTH,
)

fun timeOfDay(context: Context, ts: Long): String = DateUtils.formatDateTime(context, ts, DateUtils.FORMAT_SHOW_TIME)

fun sameDay(a: Long, b: Long): Boolean {
    val ca = Calendar.getInstance().apply { timeInMillis = a }
    val cb = Calendar.getInstance().apply { timeInMillis = b }
    return ca.get(Calendar.YEAR) == cb.get(Calendar.YEAR) && ca.get(Calendar.DAY_OF_YEAR) == cb.get(Calendar.DAY_OF_YEAR)
}

private fun sameYear(a: Long, b: Long): Boolean =
    Calendar.getInstance().apply { timeInMillis = a }.get(Calendar.YEAR) == Calendar.getInstance().apply { timeInMillis = b }.get(Calendar.YEAR)

/** The contact photo, else the first letter on a color derived from the sender, else (numbers) a person glyph. */
@Composable
fun Avatar(name: String, key: String, photoUri: String?, size: Dp = 44.dp) {
    val context = LocalContext.current
    val photo = produceState<ImageBitmap?>(null, photoUri) {
        value = photoUri?.let { uri ->
            withContext(Dispatchers.IO) {
                runCatching {
                    context.contentResolver.openInputStream(Uri.parse(uri))?.use { BitmapFactory.decodeStream(it)?.asImageBitmap() }
                }.getOrNull()
            }
        }
    }.value
    if (photo != null) {
        Image(photo, contentDescription = null, contentScale = ContentScale.Crop, modifier = Modifier.size(size).clip(CircleShape))
        return
    }
    val palette = listOf(
        Color(0xFF1B6B5A), Color(0xFF3F51B5), Color(0xFF8E24AA), Color(0xFFD84315), Color(0xFF00838F),
        Color(0xFF6D4C41), Color(0xFF2E7D32), Color(0xFFAD1457),
    )
    val color = palette[(key.hashCode() and 0x7fffffff) % palette.size]
    // Unknown numbers have no meaningful initial (it would be an area-code digit), so show a person glyph instead.
    val initial = name.firstOrNull { it.isLetter() }?.uppercase()
    Box(Modifier.size(size).clip(CircleShape).background(color), contentAlignment = Alignment.Center) {
        if (initial != null) {
            Text(initial, color = Color.White, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
        } else {
            Icon(Icons.Filled.Person, contentDescription = null, tint = Color.White, modifier = Modifier.size(size * 0.6f))
        }
    }
}
