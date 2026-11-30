package edu.umass.focuslocal;
import android.app.*;
import android.content.*;
import android.os.*;
import android.util.Log;

public final class FocusService extends Service {
 public static volatile boolean httpReady=false;
 public static volatile String failure=null;
 private LocalHttpServer server;
 @Override public void onCreate(){super.onCreate();failure=null;httpReady=false;
  NotificationManager manager=(NotificationManager)getSystemService(NOTIFICATION_SERVICE);
  manager.createNotificationChannel(new NotificationChannel("focus-local","Focus 本地服务",NotificationManager.IMPORTANCE_LOW));
  Intent stop=new Intent(this,FocusService.class).setAction("stop");
  PendingIntent stopIntent=PendingIntent.getService(this,2,stop,PendingIntent.FLAG_UPDATE_CURRENT|PendingIntent.FLAG_IMMUTABLE);
  PendingIntent open=PendingIntent.getActivity(this,1,new Intent(this,BrowserLauncher.class),PendingIntent.FLAG_UPDATE_CURRENT|PendingIntent.FLAG_IMMUTABLE);
  Notification note=new Notification.Builder(this,"focus-local").setSmallIcon(android.R.drawable.ic_menu_view).setContentTitle("Focus 平板本地服务运行中").setContentText("浏览器与模型均在平板本机运行").setContentIntent(open).setOngoing(true).addAction(new Notification.Action.Builder(null,"停止服务",stopIntent).build()).build();
  startForeground(7,note);
  new Thread(()->{try{server=new LocalHttpServer(this);server.start();httpReady=true;}catch(Throwable e){failure=e.toString();Log.e("FocusLocal","Service startup",e);stopSelf();}},"Focus-server-start").start();
 }
 @Override public int onStartCommand(Intent intent,int flags,int id){if(intent!=null&&"stop".equals(intent.getAction())){stopSelf();return START_NOT_STICKY;}return START_NOT_STICKY;}
 @Override public IBinder onBind(Intent intent){return null;}
 @Override public void onDestroy(){httpReady=false;if(server!=null)server.close();stopForeground(true);super.onDestroy();}
}
