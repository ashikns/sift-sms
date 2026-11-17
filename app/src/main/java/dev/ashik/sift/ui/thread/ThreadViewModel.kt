package dev.ashik.sift.ui.thread

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import dev.ashik.sift.data.db.ConversationRow
import dev.ashik.sift.data.db.Folder
import dev.ashik.sift.data.db.MsgType
import dev.ashik.sift.data.db.ThreadMessageRow
import dev.ashik.sift.di.AppGraph
import dev.ashik.sift.notifications.ThreadView
import dev.ashik.sift.spamcore.UserLabel
import dev.ashik.sift.ui.navigation.ThreadKey
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

@OptIn(ExperimentalCoroutinesApi::class)
class ThreadViewModel(private val graph: AppGraph, key: ThreadKey) : ViewModel() {
    private val threadId = MutableStateFlow(key.threadId.takeIf { it > 0 })

    /** The tab this view of the thread belongs to: it shows, marks read and deletes only the messages in it. */
    val folder = key.folder

    val conversation: StateFlow<ConversationRow?> = threadId
        .flatMapLatest { id -> if (id == null) flowOf(null) else graph.db.conversations().observe(id) }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), null)

    val messages: StateFlow<List<ThreadMessageRow>?> = threadId
        .flatMapLatest { id -> if (id == null) flowOf(emptyList()) else graph.db.messages().observeThread(id, folder) }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), null)

    /** Whether this view of the thread is muted: its new messages post no notification. */
    val muted: StateFlow<Boolean> = threadId
        .flatMapLatest { id -> if (id == null) flowOf(false) else graph.mutes.flow.map { ThreadView(id, folder) in it } }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), false)

    /** Whether this tab notifies at all, so muting it means something: Inbox does, Spam only with spam notifications on. */
    val notifies: StateFlow<Boolean> = (if (folder == Folder.INBOX) flowOf(true) else graph.settings.flow.map { it.spamNotifications })
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), folder == Folder.INBOX)

    /** For each mark, the job that re-checks this thread with the retrained model. */
    private val _rechecks = MutableSharedFlow<Job>(extraBufferCapacity = 4)
    val rechecks: SharedFlow<Job> = _rechecks

    init {
        val address = key.address
        if (threadId.value == null && address != null) {
            viewModelScope.launch {
                val senderKey = graph.normalizer.normalize(address).key
                graph.db.messages().threadForSender(senderKey)?.let { threadId.value = it }
            }
        }
    }

    val currentThreadId: Long? get() = threadId.value

    fun markMessage(messageId: Long, label: UserLabel) = viewModelScope.launch {
        graph.feedback.markMessages(listOf(messageId), label)?.let { _rechecks.emit(it) }
    }

    fun setMuted(muted: Boolean) {
        val id = threadId.value ?: return
        viewModelScope.launch { graph.mutes.setMuted(ThreadView(id, folder), muted) }
    }

    fun deleteMessage(messageId: Long) = viewModelScope.launch { runCatching { graph.repository.deleteMessages(listOf(messageId)) } }

    fun deleteConversation(onDone: () -> Unit) {
        val id = threadId.value ?: return onDone()
        viewModelScope.launch {
            graph.notifier.cancel(id, folder)
            runCatching { graph.repository.deleteFolder(listOf(id), folder) }
            onDone()
        }
    }

    /** Marks the messages this view shows read; the thread's messages in the other tab keep their state. */
    fun markReadIfNeeded(rows: List<ThreadMessageRow>) {
        val id = threadId.value ?: return
        if (rows.any { it.type == MsgType.INBOX && !it.read }) {
            viewModelScope.launch {
                graph.repository.markRead(id, folder)
                graph.notifier.cancel(id, folder)
            }
        }
    }
}
