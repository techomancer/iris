package io.github.danifunker.iris

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder

/**
 * Keeps the app alive for as long as it takes to save a running machine's
 * state and stop it, after IRIS left the screen. It does nothing itself: the
 * controllers do the work, and it ends once no machine runs.
 */
class SuspendService : Service() {
    private val watch = object : Runnable {
        override fun run() {
            if (Iris.running) Iris.later(250, this) else stopSelf()
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val channel = NotificationChannel(CHANNEL, Iris.word("android-suspending"), NotificationManager.IMPORTANCE_LOW)
        getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
        val note = Notification.Builder(this, CHANNEL)
            .setSmallIcon(android.R.drawable.ic_media_pause)
            .setContentTitle(Iris.word("android-suspending"))
            .build()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            startForeground(1, note, ServiceInfo.FOREGROUND_SERVICE_TYPE_SHORT_SERVICE)
        } else {
            startForeground(1, note)
        }
        watch.run()
        return START_NOT_STICKY
    }

    override fun onTimeout(startId: Int) = stopSelf()

    override fun onDestroy() {
        Iris.cancel(watch)
        super.onDestroy()
    }

    companion object {
        private const val CHANNEL = "suspend"

        fun start(context: Context) {
            try {
                context.startForegroundService(Intent(context, SuspendService::class.java))
            } catch (_: IllegalStateException) {
                // Too late to ask: the machine is suspended all the same, in
                // whatever time Android leaves.
            }
        }
    }
}
