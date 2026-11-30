package edu.umass.focuslocal;

import android.content.*;
import android.content.pm.PackageManager;
import android.graphics.*;
import android.hardware.camera2.*;
import android.media.*;
import android.os.*;
import android.util.*;
import android.view.*;
import java.nio.ByteBuffer;
import java.util.*;

/** Native Camera2 capture with a bounded timestamped queue. No browser camera API. */
public final class NativeCamera implements AutoCloseable {
 public static final class Frame {public final Bitmap bitmap;public final double seconds;Frame(Bitmap b,double s){bitmap=b;seconds=s;}}
 private final ArrayDeque<Frame> queue=new ArrayDeque<>();
 private HandlerThread thread;private CameraDevice camera;private CameraCaptureSession session;private ImageReader reader;
 private volatile boolean closed=false,paused=false,latestOnly=false;public volatile String error="";public volatile boolean overflow=false;
 private volatile int captureEpoch;
 private long firstNs=0,lastNs=0;private int rotation;
 public NativeCamera(Context context)throws Exception{
  if(context.checkSelfPermission(android.Manifest.permission.CAMERA)!=PackageManager.PERMISSION_GRANTED)throw new SecurityException("Open Focus Local and allow its camera permission first.");
  CameraManager manager=(CameraManager)context.getSystemService(Context.CAMERA_SERVICE);String id=null;CameraCharacteristics details=null;
  for(String candidate:manager.getCameraIdList()){CameraCharacteristics value=manager.getCameraCharacteristics(candidate);if(id==null||Integer.valueOf(CameraCharacteristics.LENS_FACING_BACK).equals(value.get(CameraCharacteristics.LENS_FACING))){id=candidate;details=value;if(Integer.valueOf(CameraCharacteristics.LENS_FACING_BACK).equals(value.get(CameraCharacteristics.LENS_FACING)))break;}}
  if(id==null)throw new IllegalStateException("No camera available");
  int display=((WindowManager)context.getSystemService(Context.WINDOW_SERVICE)).getDefaultDisplay().getRotation();int degrees=display*90,sensor=details.get(CameraCharacteristics.SENSOR_ORIENTATION);rotation=(sensor-degrees+360)%360;
  android.hardware.camera2.params.StreamConfigurationMap map=details.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);Size chosen=null;double best=Double.MAX_VALUE;
  for(Size size:map.getOutputSizes(ImageFormat.YUV_420_888)){double cost=Math.abs(size.getWidth()-1280)+Math.abs(size.getHeight()-720);if(cost<best){best=cost;chosen=size;}}
  thread=new HandlerThread("Focus-native-camera");thread.start();Handler handler=new Handler(thread.getLooper());reader=ImageReader.newInstance(chosen.getWidth(),chosen.getHeight(),ImageFormat.YUV_420_888,3);
  reader.setOnImageAvailableListener(source->{try(Image image=source.acquireLatestImage()){
   int epoch=captureEpoch;
   if(image==null||closed||paused)return;long ns=image.getTimestamp();if(firstNs==0)firstNs=ns;if(lastNs!=0&&ns-lastNs<90_000_000L)return;lastNs=ns;
   Bitmap bitmap=rgb(image,latestOnly?640:1280);if(rotation!=0){Matrix matrix=new Matrix();matrix.postRotate(rotation);Bitmap rotated=Bitmap.createBitmap(bitmap,0,0,bitmap.getWidth(),bitmap.getHeight(),matrix,true);if(rotated!=bitmap)bitmap.recycle();bitmap=rotated;}
   synchronized(queue){
    if(closed||paused||epoch!=captureEpoch){bitmap.recycle();return;}
    int limit=latestOnly?1:36;
    while(queue.size()>=limit){queue.removeFirst().bitmap.recycle();if(!latestOnly)overflow=true;}
    queue.addLast(new Frame(bitmap,(ns-firstNs)/1e9));
   }
  }catch(Throwable failure){if(!closed)error=failure.toString();}},handler);
  manager.openCamera(id,new CameraDevice.StateCallback(){public void onOpened(CameraDevice device){if(closed){device.close();return;}camera=device;try{device.createCaptureSession(Arrays.asList(reader.getSurface()),new CameraCaptureSession.StateCallback(){public void onConfigured(CameraCaptureSession value){if(closed){value.close();return;}session=value;try{CaptureRequest.Builder request=device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);request.addTarget(reader.getSurface());request.set(CaptureRequest.CONTROL_AF_MODE,CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO);value.setRepeatingRequest(request.build(),null,handler);}catch(Exception failure){error=failure.toString();}}public void onConfigureFailed(CameraCaptureSession value){error="Native camera session failed";}},handler);}catch(Exception failure){error=failure.toString();}}
   public void onDisconnected(CameraDevice device){error="Camera disconnected";device.close();}public void onError(CameraDevice device,int code){error="Camera error "+code;device.close();}},handler);
 }
 public static Bitmap rgb(Image image){
  return rgb(image,1280);
 }
 public static Bitmap rgb(Image image,int maximumWidth){
  Rect crop=image.getCropRect();int w=Math.min(maximumWidth,crop.width()),h=Math.max(1,crop.height()*w/crop.width());int[] colors=new int[w*h];Image.Plane[] planes=image.getPlanes();ByteBuffer yy=planes[0].getBuffer(),uu=planes[1].getBuffer(),vv=planes[2].getBuffer();int ybase=yy.position(),ubase=uu.position(),vbase=vv.position();
  for(int y=0;y<h;y++)for(int x=0;x<w;x++){int px=crop.left+x*crop.width()/w,py=crop.top+y*crop.height()/h;int l=(yy.get(ybase+py*planes[0].getRowStride()+px*planes[0].getPixelStride())&255)-16,u=(uu.get(ubase+(py/2)*planes[1].getRowStride()+(px/2)*planes[1].getPixelStride())&255)-128,v=(vv.get(vbase+(py/2)*planes[2].getRowStride()+(px/2)*planes[2].getPixelStride())&255)-128;int c=298*Math.max(0,l),r=Math.max(0,Math.min(255,(c+409*v+128)>>8)),g=Math.max(0,Math.min(255,(c-100*u-208*v+128)>>8)),b=Math.max(0,Math.min(255,(c+516*u+128)>>8));colors[y*w+x]=0xff000000|(r<<16)|(g<<8)|b;}
  return Bitmap.createBitmap(colors,w,h,Bitmap.Config.ARGB_8888);
 }
 public ArrayList<Frame> drain(){synchronized(queue){ArrayList<Frame> frames=new ArrayList<>(queue);queue.clear();return frames;}}
 public void setCapture(boolean pause,boolean newestOnly){
  synchronized(queue){
   captureEpoch++;paused=pause;latestOnly=newestOnly;overflow=false;
   while(!queue.isEmpty())queue.removeFirst().bitmap.recycle();
  }
 }
 public void close(){closed=true;if(session!=null)session.close();if(camera!=null)camera.close();if(reader!=null)reader.close();if(thread!=null)thread.quitSafely();synchronized(queue){while(!queue.isEmpty())queue.removeFirst().bitmap.recycle();}}
}
