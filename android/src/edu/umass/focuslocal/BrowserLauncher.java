package edu.umass.focuslocal;
import android.app.*;
import android.content.*;
import android.net.Uri;
import android.os.*;
import android.widget.*;
import android.graphics.Color;

public final class BrowserLauncher extends Activity {
 private final Handler handler=new Handler();
 private TextView text;
 private boolean leaving=false,permissionPending=false;
 @Override public void onCreate(Bundle state){
  super.onCreate(state);LinearLayout layout=new LinearLayout(this);layout.setGravity(17);layout.setOrientation(1);layout.setBackgroundColor(0xfff3f3ed);
  text=new TextView(this);text.setText("开启服务…");text.setTextColor(0xff20351e);text.setTextSize(26);layout.addView(text);ProgressBar loading=new ProgressBar(this);layout.addView(loading);setContentView(layout);
  startForegroundService(new Intent(this,FocusService.class));handler.postDelayed(this::waitForService,250);
  if(checkSelfPermission(android.Manifest.permission.CAMERA)!=android.content.pm.PackageManager.PERMISSION_GRANTED){permissionPending=true;requestPermissions(new String[]{android.Manifest.permission.CAMERA},42);}
 }
 @Override public void onRequestPermissionsResult(int request,String[] permissions,int[] results){super.onRequestPermissionsResult(request,permissions,results);permissionPending=false;}
 private void waitForService(){if(isFinishing()||leaving)return;if(permissionPending){handler.postDelayed(this::waitForService,250);return;}if(FocusService.failure!=null){text.setText("服务启动失败："+FocusService.failure);return;}if(FocusService.httpReady){
  leaving=true;Intent browser=new Intent(Intent.ACTION_VIEW,Uri.parse("http://localhost:8765/"));
  try{browser.setPackage("com.android.chrome");startActivity(browser);}catch(ActivityNotFoundException e){browser.setPackage(null);startActivity(browser);}finish();
 }else handler.postDelayed(this::waitForService,250);}
 @Override protected void onDestroy(){handler.removeCallbacksAndMessages(null);super.onDestroy();}
}
