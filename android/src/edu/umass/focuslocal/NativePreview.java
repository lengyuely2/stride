package edu.umass.focuslocal;
import android.graphics.*;
import android.os.SystemClock;
import android.util.Base64;
import org.json.*;
import java.io.*;
import java.util.*;

/** Native real-time presentation is independent of slow, ordered background inference. */
public final class NativePreview implements AutoCloseable {
 private static final class Stored {final Bitmap bitmap;final double time;Stored(Bitmap b,double t){bitmap=b;time=t;}}
 private static final class Recovery {final Bitmap bitmap;final boolean[] mask;final double time;Recovery(Bitmap b,boolean[] m,double t){bitmap=b;mask=m.clone();time=t;}}
 private final File file,exportTarget;private final double initialTime;private final Thread thread;private final ArrayDeque<Stored> history=new ArrayDeque<>();
 private NativeRecorder recorder;private volatile File result;private volatile String exportError="";
 private Bitmap initial,latest;private double latestTime=-1;private boolean[] mask;private NativeMotion motion;private volatile boolean closed=false,suspended=false;private volatile double time=0;private volatile String state="starting",reason="";private volatile String published="{}";private Recovery pending;private int sequence=0;
 public NativePreview(File file,Bitmap image,boolean[] selected,double seconds){this(file,image,selected,seconds,null);}
 public NativePreview(File file,Bitmap image,boolean[] selected,double seconds,File exportTarget){this.file=file;this.exportTarget=exportTarget;initial=image.copy(Bitmap.Config.ARGB_8888,false);mask=selected.clone();time=initialTime=seconds;thread=new Thread(this::run,"Focus-native-preview");thread.start();}
 public File resultFile(){return result;}
 public String exportError(){return exportError;}
 private void finishRecording(){if(recorder!=null){NativeRecorder old=recorder;recorder=null;try{old.close();if(exportError.isEmpty())result=old.file;}catch(Throwable error){exportError=error.toString();}}}
 public double time(){return time;}
 public boolean ended(){return state.equals("ended");}
 public synchronized NativeVideo.Frame latestFrame(double after){return latest!=null&&latestTime>after+.001?new NativeVideo.Frame(latest.copy(Bitmap.Config.ARGB_8888,false),latestTime):null;}
 public JSONObject snapshot()throws JSONException{return new JSONObject(published);}
 public void suspend(String reason){suspended=true;this.reason=reason;}
 public synchronized void recover(Bitmap image,boolean[] candidate,double seconds){if(closed)return;if(pending!=null)pending.bitmap.recycle();pending=new Recovery(image.copy(Bitmap.Config.ARGB_8888,false),candidate,seconds);}
 private synchronized Recovery take(){if(pending==null||pending.time>time+.04)return null;Recovery result=pending;pending=null;return result;}
 private void replay(Recovery recovery){
  NativeMotion replacement=null;try{
   if(history.isEmpty()||recovery.time<history.peekFirst().time-.15){reason="Recovery is older than the bounded native frame history.";suspended=true;return;}
   replacement=new NativeMotion(recovery.bitmap,recovery.mask);boolean ok=true;for(Stored frame:history)if(frame.time>recovery.time+.01&&!replacement.update(frame.bitmap)){ok=false;break;}
   if(!ok){reason="Historical target found, but its motion could not be followed to the displayed frame.";suspended=true;return;}
   if(motion!=null)motion.close();motion=replacement;replacement=null;mask=recovery.mask;suspended=false;reason="Recovered target followed through native frame history to the displayed timestamp.";
  }finally{if(replacement!=null)replacement.close();recovery.bitmap.recycle();}
 }
 private void run(){NativeVideo video=null;Bitmap current=null;try{
  motion=new NativeMotion(initial,mask);current=initial;initial=null;history.add(new Stored(Bitmap.createScaledBitmap(current,320,180,true),initialTime));if(exportTarget!=null)try{recorder=new NativeRecorder(exportTarget);}catch(Exception error){exportError=error.toString();}publish(current);
  video=new NativeVideo(file,640);long wall=SystemClock.elapsedRealtime();NativeVideo.Frame next;
  while(!closed&&(next=video.next())!=null){
   if(next.seconds<=initialTime+.01){next.bitmap.recycle();continue;}
   long due=wall+Math.round((next.seconds-initialTime)*1000),wait=due-SystemClock.elapsedRealtime();if(wait>0)Thread.sleep(wait);if(closed){next.bitmap.recycle();break;}
   if(current!=null)current.recycle();current=next.bitmap;time=next.seconds;
   history.addLast(new Stored(Bitmap.createScaledBitmap(current,320,180,true),time));while(history.size()>320)history.removeFirst().bitmap.recycle();
   if(motion!=null&&!motion.lost&&!motion.update(current)){suspended=true;reason="Live native motion uncertain; backend is checking earlier frames.";}
   Recovery recovery=take();if(recovery!=null)replay(recovery);
   state="playing";publish(current);
  }
  if(!closed){finishRecording();state="ended";publish(current);while(!closed){Recovery recovery=take();if(recovery!=null)replay(recovery);publish(current);Thread.sleep(500);}}
 }catch(InterruptedException ignored){}catch(Throwable error){state="error";reason=error.toString();if(current!=null)publish(current);}finally{finishRecording();if(video!=null)video.close();if(current!=null)current.recycle();if(initial!=null)initial.recycle();if(motion!=null)motion.close();while(!history.isEmpty())history.removeFirst().bitmap.recycle();synchronized(this){if(pending!=null){pending.bitmap.recycle();pending=null;}}}}
 private void publish(Bitmap current){if(current==null)return;synchronized(this){if(!closed&&(latest==null||time!=latestTime)){if(latest!=null)latest.recycle();latest=current.copy(Bitmap.Config.ARGB_8888,false);latestTime=time;}}Bitmap frame=current.copy(Bitmap.Config.ARGB_8888,true);try{
  boolean visible=!suspended&&motion!=null&&!motion.lost;
  if(visible){int[] pixels=new int[65536];for(int i=0;i<pixels.length;i++)pixels[i]=mask[i]?0x886ceb8b:0;Bitmap overlay=Bitmap.createBitmap(pixels,256,256,Bitmap.Config.ARGB_8888);float dx=(float)(motion.dx/320*frame.getWidth()),dy=(float)(motion.dy/180*frame.getHeight());new Canvas(frame).drawBitmap(overlay,null,new RectF(dx,dy,dx+frame.getWidth(),dy+frame.getHeight()),new Paint(Paint.FILTER_BITMAP_FLAG));overlay.recycle();}
  if(recorder!=null)try{recorder.add(frame,time);}catch(Exception error){exportError=error.toString();finishRecording();}
  ByteArrayOutputStream bytes=new ByteArrayOutputStream();frame.compress(Bitmap.CompressFormat.JPEG,80,bytes);published=new JSONObject().put("previewSequence",++sequence).put("displaySeconds",time).put("previewState",state).put("displayTracking",visible).put("displayDetail",reason).put("image","data:image/jpeg;base64,"+Base64.encodeToString(bytes.toByteArray(),Base64.NO_WRAP)).put("width",frame.getWidth()).put("height",frame.getHeight()).toString();
 }catch(JSONException ignored){}finally{frame.recycle();}}
 public void close(){closed=true;thread.interrupt();try{thread.join(1500);}catch(InterruptedException error){Thread.currentThread().interrupt();}synchronized(this){if(latest!=null)latest.recycle();latest=null;}}
}
