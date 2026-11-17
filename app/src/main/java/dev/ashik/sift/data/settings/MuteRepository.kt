package dev.ashik.sift.data.settings

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.PreferenceDataStoreFactory
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringSetPreferencesKey
import androidx.datastore.preferences.preferencesDataStoreFile
import dev.ashik.sift.notifications.ThreadView
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map

/**
 * The conversations muted in a tab, until unmuted: their new messages in that tab arrive unread as usual but post no
 * notification. Kept outside the database, which is rebuilt from the SMS store, because thread ids come from the store.
 */
class MuteRepository(context: Context) {
    private val store: DataStore<Preferences> =
        PreferenceDataStoreFactory.create(produceFile = { context.preferencesDataStoreFile("mutes") })

    val flow: Flow<Set<ThreadView>> = store.data.map { p -> p[MUTED].orEmpty().mapNotNullTo(HashSet(), ::decode) }

    suspend fun isMuted(view: ThreadView): Boolean = view in flow.first()

    suspend fun setMuted(view: ThreadView, muted: Boolean) = store.edit { p ->
        val keys = p[MUTED].orEmpty()
        p[MUTED] = if (muted) keys + encode(view) else keys - encode(view)
    }

    /** Forgets the mutes of threads gone from the SMS store (it never reuses a thread id). */
    suspend fun retainThreads(threadIds: Set<Long>) {
        if (flow.first().all { it.threadId in threadIds }) return
        store.edit { p -> p[MUTED] = p[MUTED].orEmpty().filterTo(HashSet()) { decode(it)?.threadId in threadIds } }
    }

    private fun encode(view: ThreadView) = "${view.threadId}:${view.folder}"

    private fun decode(key: String): ThreadView? {
        val threadId = key.substringBefore(':').toLongOrNull() ?: return null
        val folder = key.substringAfter(':').toIntOrNull() ?: return null
        return ThreadView(threadId, folder)
    }

    private companion object {
        val MUTED = stringSetPreferencesKey("muted")
    }
}
