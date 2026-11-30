package edu.umass.focuslocal;

import android.content.Context;
import android.graphics.*;
import android.media.MediaMetadataRetriever;
import android.os.SystemClock;
import android.util.Base64;
import org.json.*;
import java.io.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicBoolean;

/** One ordered native owner of source frames, optical flow, identity and model memory. */
public final class NativeSession implements AutoCloseable {
 private final Context context;private final LocalModel model;private final ExecutorService worker;
 private final ScheduledExecutorService ticker=Executors.newSingleThreadScheduledExecutor();private final AtomicBoolean queued=new AtomicBoolean();
 private NativeVideo video;private NativeCamera camera;private Bitmap current;private NativeMotion motion;
 private boolean running=false,frozen=true,uncertain=false,selected=false;private String kind="video",label="",state="idle",detail="Choose a source";
 private double seconds=0,duration=0,lastNeural=0,lastKnown=0,cx=0,cy=0,vx=0,vy=0;private NativeMotion.Geometry anchor;
 private boolean[] overlay,lastRecovery;private int recoveryHits=0,sequence=0,modelUpdates=0,acceptedUpdates=0;private long modelMs=0;private double lastOverlayX=0,lastOverlayY=0,recoveryDx=0,recoveryDy=0;
 private boolean boxPrompt;private float[] selectedPoints;private final ArrayList<LocalModel.Result> candidates=new ArrayList<>();private final ArrayList<float[]> prompts=new ArrayList<>();
 private volatile String snapshot="{}";private final ArrayList<JSONObject> events=new ArrayList<>();private String runId="";
 private NativeRecorder recorder;private volatile File resultFile;private String exportError="";
 private NativeIdentity identity;private boolean recoverySignature=false;
 private volatile NativePreview preview;private File sourceFile;
 private JointCadence cadence;private int sourceFrames,stableFrames;
 private WholeObjectTracker whole;
 private JointTracker joint;private boolean jointActive;private JointTracker.Frame lastJoint;
 private String trackerName(){return whole!=null?"stride-whole":jointActive?"stride-joint":edgeMemory?"edgetam-memory":"hybrid";}
 private int memories(){return jointActive&&lastJoint!=null?lastJoint.memories:model.memorySize();}
 private boolean accuracyFirst=true,edgeMemory=true;
 public File resultFile(){return resultFile;}
 public NativeSession(Context context,LocalModel model,ExecutorService worker){this.context=context;this.model=model;this.worker=worker;ticker.scheduleWithFixedDelay(()->{if(queued.compareAndSet(false,true))worker.execute(()->{try{tick();}catch(Throwable e){running=false;state="error";detail=e.toString();publish();}finally{queued.set(false);}});},10,10,TimeUnit.MILLISECONDS);}
 public JSONObject snapshot(long after)throws JSONException{
  JSONObject value=new JSONObject(snapshot);NativePreview live=preview;if(live!=null){JSONObject display=live.snapshot();if(display.has("image")){value.put("analysisSeconds",value.optDouble("seconds")).put("seconds",display.getDouble("displaySeconds")).put("image",display.getString("image")).put("width",display.getInt("width")).put("height",display.getInt("height")).put("previewState",display.getString("previewState")).put("sequence",(long)value.optInt("sequence")*100000+display.getInt("previewSequence"));
   if(value.optBoolean("running")){boolean visible=display.optBoolean("displayTracking");value.put("state",visible?"tracking":"searching").put("uncertain",!visible).put("detail",(display.optString("previewState").equals("ended")?"Playback finished; final model result pending. ":"Native video playback continues independently. ")+"Last model input: "+String.format(java.util.Locale.US,"%.1f",value.optDouble("analysisSeconds"))+" s. "+display.optString("displayDetail"));}
  }}if(value.optLong("sequence")==after)value.remove("image");return value;
 }
 public JSONObject diagnostics()throws JSONException{JSONObject value=new JSONObject();value.put("runId",runId).put("engine","Android native").put("tracker",trackerName()).put("events",new JSONArray(events));return value.put("sourceFrames",sourceFrames).put("stableFrames",stableFrames).put("adaptive",cadence!=null);}
 public JSONObject source(String source,File file,String name)throws Exception{
  running=false;releaseSource();clearTarget();kind=source;label=name;seconds=0;duration=0;frozen=true;state="ready";detail="Draw around a target. Source decoding runs in Android.";events.clear();runId=Long.toString(System.currentTimeMillis());
  if(source.equals("camera")){camera=new NativeCamera(context);camera.setCapture(false,true);frozen=false;state="camera starting";detail="Camera2 is capturing on this tablet.";}
  else{sourceFile=file;video=new NativeVideo(file);duration=video.duration;NativeVideo.Frame first=video.next();if(first==null)throw new IOException("Empty video");seconds=first.seconds;setCurrent(first.bitmap);}
  publish();return snapshot(-1);
 }
 private void setCurrent(Bitmap bitmap){if(current!=null&&current!=bitmap)current.recycle();current=bitmap;}
 private void clearTarget(){if(whole!=null){whole.close();whole=null;}cadence=null;sourceFrames=stableFrames=0;jointActive=false;lastJoint=null;if(joint!=null)joint.reset();model.resetTracking();if(motion!=null)motion.close();motion=null;if(identity!=null)identity.close();identity=null;overlay=null;selected=false;boxPrompt=false;selectedPoints=null;candidates.clear();prompts.clear();lastRecovery=null;recoveryHits=0;recoverySignature=false;uncertain=false;modelUpdates=0;acceptedUpdates=0;vx=vy=0;}
 public JSONObject control(JSONObject command)throws Exception{
  String action=command.getString("action");
  if(preview!=null&&(action.equals("stop")||action.equals("freeze")||action.equals("find"))){double at=preview.time();preview.close();preview=null;NativeVideo.Frame frame;while(video!=null&&seconds<at-.08&&(frame=video.next())!=null){seconds=frame.seconds;setCurrent(frame.bitmap);}running=false;}
  if(action.equals("stop")){if(camera!=null)camera.setCapture(true,true);running=false;frozen=true;finishRecording();clearTarget();state="stopped";detail="Native tracking paused. Select a target to continue.";}
  else if(action.equals("closeCamera")){running=false;frozen=true;if(camera!=null){camera.close();camera=null;}setCurrent(null);clearTarget();state="camera stopped";detail="Native camera released. Enable the camera to start again.";}
  else if(action.equals("freeze")){
   if(current==null)throw new IllegalStateException("Wait for a camera frame before freezing.");
   if(camera!=null)camera.setCapture(true,true);running=false;frozen=true;finishRecording();clearTarget();state="frozen";detail="Choose one object in this exact native frame.";}
  else if(action.equals("preview")){if(camera==null)throw new IllegalStateException("Open the camera source first");running=false;frozen=false;clearTarget();camera.setCapture(false,true);state="preview";}
  else if(action.equals("find")){
   if(current==null)throw new IllegalStateException("Wait for the first source frame");if(camera!=null)camera.setCapture(true,true);running=false;frozen=true;clearTarget();
   JSONArray box=command.optJSONArray("box");boxPrompt=box!=null;
   if(boxPrompt && (box.length()!=4||box.getDouble(0)>=box.getDouble(2)||box.getDouble(1)>=box.getDouble(3)))
       throw new IllegalArgumentException("Draw a box around one whole object");
   JSONArray seeds=boxPrompt?new JSONArray().put(box):command.getJSONArray("prompts");if(seeds.length()<1||seeds.length()>3)throw new IllegalArgumentException("Choose one to three prompt pairs");
   for(int i=0;i<seeds.length();i++){JSONArray values=seeds.getJSONArray(i);float[] p=new float[4];for(int j=0;j<4;j++){p[j]=(float)values.getDouble(j);if(!Float.isFinite(p[j])||p[j]<0||p[j]>1)throw new IllegalArgumentException("Point outside image");}LocalModel.Result result=model.segment(current,p[0],p[1],p[2],p[3],"",boxPrompt);if(result.area()<30)continue;boolean duplicate=false;for(LocalModel.Result other:candidates)if(LocalModel.duplicate(result,other))duplicate=true;JSONArray excluded=command.optJSONArray("exclude");if(excluded!=null)for(int j=0;j<excluded.length();j++){JSONArray point=excluded.getJSONArray(j);int x=(int)(point.getDouble(0)*256),y=(int)(point.getDouble(1)*256);if(x>=0&&x<256&&y>=0&&y<256&&result.mask[y*256+x])duplicate=true;}if(!duplicate){candidates.add(result);prompts.add(p);}}
   JSONArray options=new JSONArray();for(int i=0;i<candidates.size();i++)options.put(new JSONObject().put("index",i).put("image",jpeg(current,candidates.get(i).mask,0,0)).put("score",candidates.get(i).score));state="choose target";detail="Select the highlighted object you intended.";publish();return new JSONObject().put("choices",options).put("snapshot",snapshot(-1));
  }
  else if(action.equals("select")){int index=command.getInt("index");selectedPoints=prompts.get(index);overlay=candidates.get(index).mask;selected=true;state="target selected";detail="Start native tracking.";}
  else if(action.equals("start")&&command.optString("tracker").equals("stride-whole")){
   if(running||(video==null&&camera==null)||!selected||!frozen||!boxPrompt||current==null)throw new IllegalStateException("Freeze the image and confirm a box around one whole object.");
   startWhole();publish();return snapshot(-1);
  }
  else if(action.equals("start")&&command.optString("tracker").equals("stride-joint")){
   if(!selected||selectedPoints==null||current==null)throw new IllegalStateException("Choose and confirm your target first.");
   if(running)throw new IllegalStateException("Stop current tracking before starting again.");
   startJoint(command.optString("mode").equals("adaptive"));if(camera!=null)camera.setCapture(false,true);publish();return snapshot(-1);
  }
  else if(action.equals("start")){
   accuracyFirst=!command.optString("mode","live").equals("live");edgeMemory=!command.optString("tracker","edgetam-memory").equals("hybrid");if(!selected||selectedPoints==null||current==null)throw new IllegalStateException("Confirm a target first");float[] p=selectedPoints;LocalModel.Result initial=model.segment(current,p[0],p[1],p[2],p[3],"start",boxPrompt);if(!initial.memoryStored)throw new IllegalStateException("Initial target memory was not reliable");if(motion!=null)motion.close();motion=edgeMemory?null:new NativeMotion(current,initial.mask);overlay=initial.mask;anchor=NativeMotion.geometry(initial.mask);cx=anchor.x;cy=anchor.y;lastKnown=lastNeural=seconds;vx=vy=0;lastOverlayX=lastOverlayY=0;uncertain=false;lastRecovery=null;recoveryHits=0;modelUpdates=1;acceptedUpdates=1;modelMs=initial.milliseconds;running=true;frozen=false;state="tracking";detail="Android owns decoding, motion, identity and memory updates.";log(initial,"initial target anchored",true);finishRecording();resultFile=null;exportError="";if(kind.equals("video")&&accuracyFirst)try{recorder=new NativeRecorder(new File(context.getFilesDir(),"native-result-"+System.currentTimeMillis()+".mp4"));}catch(Exception error){exportError=error.toString();}
  }
  else throw new IllegalArgumentException("Unknown native action");
  if(action.equals("start")){if(camera!=null)camera.setCapture(false,edgeMemory);accuracyFirst=!command.optString("mode","live").equals("live");if(identity!=null)identity.close();identity=edgeMemory?null:new NativeIdentity(current,overlay);recoverySignature=false;if(preview!=null){preview.close();preview=null;}if(kind.equals("video")&&!accuracyFirst)preview=new NativePreview(sourceFile,current,overlay,seconds,new File(context.getFilesDir(),"native-live-"+System.currentTimeMillis()+".mp4"));detail=!accuracyFirst&&kind.equals("video")?"Live playback: EdgeTAM processes the latest available image, skipping intermediate inference frames. Optical flow only carries the display mask; memory decisions remain neural.":edgeMemory?"EdgeTAM native memory: each processed frame reads the target bank; uncertain frames do not overwrite it.":accuracyFirst?"Accuracy first: finish recognition for this frame before decoding the next. MP4 export is native.":"Independent playback with ordered background lookup.";}
  publish();return snapshot(-1);
 }
 private void tick()throws Exception{
  if(camera!=null){if(!camera.error.isEmpty())throw new IllegalStateException(camera.error);if(frozen)return;ArrayList<NativeCamera.Frame> frames=camera.drain();if(frames.isEmpty())return;
   if(camera.overflow&&running){uncertain=true;camera.overflow=false;detail="Camera queue overflow: identity requires confirmation; memory protected.";lastKnown=Math.min(lastKnown,frames.get(0).seconds-2);}
   // Live capture uses the newest queued frame rather than building up inference latency.
   // Saved video remains strictly sequential; camera capture can outpace the model.
   if(edgeMemory&&frames.size()>1){for(int i=0;i<frames.size()-1;i++)frames.get(i).bitmap.recycle();NativeCamera.Frame latest=frames.get(frames.size()-1);frames.clear();frames.add(latest);}
   try{for(NativeCamera.Frame frame:frames){setCurrent(frame.bitmap);seconds=frame.seconds;if(running){if(whole!=null)captureWhole();else if(jointActive)captureJoint(joint.next(current));else if(edgeMemory)predictMemory();else advanceMotion();}}frames.clear();if(running&&!edgeMemory&&seconds-lastNeural>=.7)predict();else if(!running){state="preview";detail="Native camera preview. Freeze to select a target.";}publish();}finally{for(NativeCamera.Frame frame:frames)if(frame.bitmap!=current&&!frame.bitmap.isRecycled())frame.bitmap.recycle();}
   return;
  }
  if(video==null||!running)return;
  if(preview!=null&&edgeMemory){
   NativeVideo.Frame latest=preview.latestFrame(seconds);
   if(latest==null){if(preview.ended()){running=false;resultFile=preview.resultFile();exportError=preview.exportError();state="complete";detail="Live playback and latest-frame inference finished. Export contains the displayed masks, including uncertain intervals.";publish();saveReport();}return;}
   seconds=latest.seconds;setCurrent(latest.bitmap);predictMemory();publish();return;
  }

  if(preview!=null&&seconds+.1>preview.time()+.15)return;
  NativeVideo.Frame next=video.next();if(next==null){running=false;finishRecording();state="complete";detail=uncertain?"Video finished with target identity uncertain.":"Video finished. Inspect identity through occlusions; completion alone is not success.";publish();saveReport();return;}
  seconds=next.seconds;setCurrent(next.bitmap);
  if(whole!=null){captureWhole();}else if(jointActive){
   sourceFrames++;
   if(cadence==null||cadence.needsInference(current,seconds))captureJoint(joint.next(current));
   else stableFrames++;
  }else if(edgeMemory)predictMemory();else{advanceMotion();if(accuracyFirst||seconds-lastNeural>=(uncertain?.1:1.25)-1e-6)predict();}publish();
 }
 private void startWhole()throws Exception{
  float[] p=selectedPoints;
  LocalModel.Result first=model.segment(current,p[0],p[1],p[2],p[3],"start",true);
  if(!first.memoryStored)throw new IllegalStateException("The model could not confirm this object. Draw a tighter box.");
  finishRecording();resultFile=null;exportError="";
  whole=new WholeObjectTracker(current,first.mask,model,seconds);
  try{
   if(video!=null){
    video.setSampleRate(30);video.setMaximumWidth(640);
    recorder=new NativeRecorder(new File(context.getFilesDir(),"whole-"+System.currentTimeMillis()+".mp4"),30,current.getWidth(),current.getHeight(),sourceFile,seconds);
   }
   sourceFrames=0;stableFrames=0;events.clear();runId=Long.toString(System.currentTimeMillis());
   edgeMemory=true;accuracyFirst=true;captureWhole();
   if(camera!=null)camera.setCapture(false,true);
   running=true;frozen=false;
  }catch(Exception e){finishRecording();clearTarget();throw e;}
 }
 private void captureWhole()throws Exception{
  whole.update(current,seconds,model,camera!=null);uncertain=!whole.visible();
  if(!uncertain)acceptedUpdates++;
  modelUpdates=1+whole.modelCalls();modelMs=whole.modelMs();
  state=uncertain?"uncertain":"tracking";
  detail=uncertain?"Target hidden. Waiting for the selected object to reappear.":"Following the selected whole object. Look-alikes are excluded.";
  if(sourceFrames<6000||sourceFrames%30==0)events.add(whole.event(seconds,sourceFrames));
  sourceFrames++;
 }
 private void startJoint(boolean adaptive)throws Exception{
  if(joint==null)joint=new JointTracker(context,model);
  if(preview!=null){preview.close();preview=null;}
  JointTracker.Frame first=joint.start(current,selectedPoints,boxPrompt,duration);
  finishRecording();resultFile=null;exportError="";
  if(video!=null){
   video.setSampleRate(15);
   recorder=new NativeRecorder(new File(context.getFilesDir(),"stride-joint-"+System.currentTimeMillis()+".mp4"),15);
  }
  cadence=adaptive && video!=null?new JointCadence():null;
  if(cadence!=null)cadence.needsInference(current,seconds);
  sourceFrames=1;stableFrames=0;
  jointActive=true;edgeMemory=true;accuracyFirst=true;running=true;frozen=false;modelUpdates=0;acceptedUpdates=0;
  events.clear();runId=Long.toString(System.currentTimeMillis());captureJoint(first);
 }
 private void captureJoint(JointTracker.Frame f)throws JSONException{
  lastJoint=f;int target=f.targetSlot,distractor=1-target;overlay=f.masks[target];modelMs=f.elapsed;modelUpdates++;
  uncertain=f.boxes[target]==null;if(!uncertain)acceptedUpdates++;
  state=uncertain?"uncertain":"tracking";detail=uncertain?"Joint tracker: target is hidden.":"STRIDE joint tracking: red target, blue look-alike.";
  JSONObject entry=new JSONObject().put("sourceSeconds",seconds).put("frame",f.frame).put("sourceFrame",sourceFrames-1).put("targetSlot",target)
      .put("idFlip",f.flipped).put("corrections",f.corrections).put("reacquisitions",f.reacquisitions)
      .put("memoryFrames",f.memories).put("memoryRead",f.frame>0).put("modelMs",modelMs).put("accepted",!uncertain)
      .put("tracker","stride-joint").put("targetBox",f.boxes[target]==null?JSONObject.NULL:new JSONArray(f.boxes[target]))
      .put("distractorBox",f.boxes[distractor]==null?JSONObject.NULL:new JSONArray(f.boxes[distractor]))
      .put("width",current.getWidth()).put("height",current.getHeight());
  if(f.frame==0)entry.put("initialPrompt",boxPrompt?"box":"point").put("selection",new JSONArray(selectedPoints)).put("templateMatchScore",f.matchScore).put("templateMatchScale",f.matchScale);
  events.add(entry);
 }
 private Bitmap composeJoint(){
  Bitmap rendered=current.copy(Bitmap.Config.ARGB_8888,true);
  int[] pixels=new int[65536];int target=lastJoint.targetSlot;
  for(int i=0;i<pixels.length;i++)pixels[i]=lastJoint.masks[target][i]?0x88ff3028:lastJoint.masks[1-target][i]?0x802d80ff:0;
  Bitmap colors=Bitmap.createBitmap(pixels,256,256,Bitmap.Config.ARGB_8888);
  new Canvas(rendered).drawBitmap(colors,null,new RectF(0,0,rendered.getWidth(),rendered.getHeight()),new Paint(Paint.FILTER_BITMAP_FLAG));colors.recycle();return rendered;
 }
 private void advanceMotion(){
  // A model disagreement must not freeze a still-valid motion estimate.
  if(motion==null||motion.lost)return;
  if(!motion.update(current)){uncertain=true;state="uncertain";detail="Native optical flow lost the target. Memory is protected.";return;}
  double x=motion.reference.x+motion.dx/320,y=motion.reference.y+motion.dy/180,dt=seconds-lastKnown;
  if(dt>0&&dt<.5){double a=1-Math.exp(-dt/.18);vx=(1-a)*vx+a*(x-cx)/dt;vy=(1-a)*vy+a*(y-cy)/dt;}
  cx=x;cy=y;lastKnown=seconds;
 }
 private boolean geometryAgrees(boolean[] mask){NativeMotion.Geometry g=NativeMotion.geometry(mask);double gap=Math.max(0,seconds-lastKnown);if(gap>1.5)return false;double travel=.45*(1-Math.exp(-gap/.45)),distance=Math.hypot((g.x-cx-vx*travel)*320,(g.y-cy-vy*travel)*180),radius=Math.max(12,Math.min(70,Math.hypot(anchor.width*320,anchor.height*180)*.32+gap*18));double ratio=g.area/anchor.area;return distance<=radius&&ratio>.4&&ratio<2.2;}
 private static double iou(boolean[] a,boolean[] b){int both=0,either=0;for(int i=0;i<a.length;i++){if(a[i]&&b[i])both++;if(a[i]||b[i])either++;}return either>0?both/(double)either:0;}
 private static double motionIou(boolean[] a,boolean[] b,double dx,double dy){int both=0,either=0,sx=(int)Math.round(dx*256/320),sy=(int)Math.round(dy*256/180);for(int y=0;y<256;y++)for(int x=0;x<256;x++){int px=x-sx,py=y-sy;boolean old=px>=0&&px<256&&py>=0&&py<256&&a[py*256+px],now=b[y*256+x];if(old&&now)both++;if(old||now)either++;}return either>0?both/(double)either:0;}
 private void predictMemory()throws Exception{
  lastNeural=seconds;
  LocalModel.Result candidate=model.segment(current,0,0,0,0,"next");
  modelUpdates++;modelMs=candidate.milliseconds;
  boolean reliable=candidate.memoryToken>0&&candidate.area()>=30&&candidate.score>=.5f,accepted=false;
  String reason;
  if(!reliable){
   uncertain=true;lastRecovery=null;recoveryHits=0;
   reason="EdgeTAM target absent or low confidence. Original memory retained; continuing next-frame lookup.";
  }else{
   // After a missing mask, require two agreeing memory predictions before writing.
   // This protects the bank but is not a guarantee of identity after full occlusion.
   if(uncertain){recoveryHits=lastRecovery!=null&&iou(lastRecovery,candidate.mask)>.35?recoveryHits+1:1;lastRecovery=candidate.mask;}
   accepted=!uncertain||recoveryHits>=2;
   if(accepted)accepted=model.acceptMemory(candidate.memoryToken);
   if(accepted){
    acceptedUpdates++;overlay=candidate.mask;lastOverlayX=lastOverlayY=0;
    uncertain=false;lastRecovery=null;recoveryHits=0;
    reason="EdgeTAM memory-conditioned mask accepted. No optical-flow or ORB veto.";
   }else{
    uncertain=true;
    reason="Checking consecutive EdgeTAM memory masks; memory unchanged.";
   }
  }
  if(preview!=null){if(accepted)preview.recover(current,candidate.mask,seconds);else if(uncertain)preview.suspend("EdgeTAM is uncertain; retaining target memory.");}
  state=uncertain?"uncertain":"tracking";detail=reason;log(candidate,reason,accepted);
 }
 private void predict()throws Exception{
  lastNeural=seconds;LocalModel.Result candidate=model.segment(current,0,0,0,0,"next");modelUpdates++;modelMs=candidate.milliseconds;boolean reliable=candidate.memoryToken>0&&candidate.area()>=30&&candidate.score>=.5f,accepted=false,geometry=reliable&&geometryAgrees(candidate.mask),signature=false;String reason;
  if(reliable&&identity!=null&&(uncertain||motion.lost||!geometry))signature=identity.verify(current,candidate.mask);
  if(accuracyFirst&&kind.equals("video")&&identity!=null&&(uncertain||!reliable||!geometry)&&!signature){float[] location=identity.search(current);if(location!=null){LocalModel.Result recovered=model.segment(current,location[0],location[1],location[2],location[3],"recover");modelUpdates++;modelMs+=recovered.milliseconds;candidate=recovered;reliable=candidate.memoryToken>0&&candidate.area()>=30&&candidate.score>=.5f&&identity.verify(current,candidate.mask);signature=reliable;geometry=reliable&&geometryAgrees(candidate.mask);}}
  if(!reliable){uncertain=true;lastRecovery=null;recoveryHits=0;reason="No reliable model mask. Bank protected.";}
  else if(signature){accepted=recoverySignature;recoverySignature=true;uncertain=!accepted;lastRecovery=candidate.mask;reason=accepted?"Original masked features verified across two frames.":"Original features matched; checking another frame before identity recovery.";}
  else if(!geometry){uncertain=true;lastRecovery=null;recoveryHits=0;recoverySignature=false;reason=seconds-lastKnown>1.5?"Motion identity expired and original features not verified: confirm the returning target.":"Candidate conflicts with native motion or size. Bank protected.";}
  else if(!uncertain&&!motion.lost&&motion.overlap(candidate.mask)>.35){accepted=true;reason="Motion and memory agree.";}
  else{uncertain=true;if(lastRecovery!=null&&motionIou(lastRecovery,candidate.mask,motion.dx-recoveryDx,motion.dy-recoveryDy)>.35)recoveryHits++;else recoveryHits=1;lastRecovery=candidate.mask;recoveryDx=motion.dx;recoveryDy=motion.dy;accepted=recoveryHits>=2;reason=accepted?"Short-gap motion-consistent recovery.":"Checking a motion-consistent candidate; no memory write yet.";}
  if(accepted){accepted=model.acceptMemory(candidate.memoryToken);if(accepted){acceptedUpdates++;if(motion!=null)motion.close();motion=new NativeMotion(current,candidate.mask);overlay=candidate.mask;lastOverlayX=lastOverlayY=0;NativeMotion.Geometry g=NativeMotion.geometry(candidate.mask);cx=g.x;cy=g.y;lastKnown=seconds;uncertain=false;lastRecovery=null;recoveryHits=0;}else{uncertain=true;reason="Memory validation rejected update.";}}
  if(preview!=null){if(accepted)preview.recover(current,candidate.mask,seconds);else if(uncertain)preview.suspend(reason+" Background is checking frames in order.");}
  if(!signature)recoverySignature=false;
  state=uncertain?"uncertain":"tracking";detail=reason;log(candidate,reason,accepted);
 }
 private void log(LocalModel.Result result,String reason,boolean accepted){try{events.add(new JSONObject().put("sourceSeconds",seconds).put("sequence",sequence).put("accepted",accepted).put("uncertain",uncertain).put("reason",reason).put("modelMs",result.milliseconds).put("memoryRead",result.memoryRead).put("memoryStatus",result.memoryStatus).put("tracker",trackerName()).put("memoryFrames",result.memoryFrames).put("area",result.area()).put("score",result.score).put("cx",result.center()[0]).put("cy",result.center()[1]).put("flowQuality",motion==null?0:motion.quality));if(events.size()>2000)events.remove(0);}catch(JSONException impossible){throw new IllegalStateException(impossible);}}
 private static Bitmap compose(Bitmap frame,boolean[] mask,double dx,double dy){
  Bitmap rendered=frame.copy(Bitmap.Config.ARGB_8888,true);Canvas canvas=new Canvas(rendered);
  if(mask!=null){int[] pixels=new int[65536];for(int i=0;i<pixels.length;i++)pixels[i]=mask[i]?0x886ceb8b:0;Bitmap overlay=Bitmap.createBitmap(pixels,256,256,Bitmap.Config.ARGB_8888);float x=(float)(dx/320*frame.getWidth()),y=(float)(dy/180*frame.getHeight());canvas.drawBitmap(overlay,null,new RectF(x,y,x+frame.getWidth(),y+frame.getHeight()),new Paint(Paint.FILTER_BITMAP_FLAG));overlay.recycle();}
  return rendered;
 }
 private static String encode(Bitmap rendered){ByteArrayOutputStream bytes=new ByteArrayOutputStream();rendered.compress(Bitmap.CompressFormat.JPEG,80,bytes);return "data:image/jpeg;base64,"+Base64.encodeToString(bytes.toByteArray(),Base64.NO_WRAP);}
 private static String jpeg(Bitmap frame,boolean[] mask,double dx,double dy){Bitmap rendered=compose(frame,mask,dx,dy);try{return encode(rendered);}finally{rendered.recycle();}}
 private void publish(){try{JSONObject value=new JSONObject().put("engine","Android native").put("tracker",trackerName()).put("source",kind).put("sourceName",label).put("cameraOpen",camera!=null).put("state",state).put("detail",detail).put("sequence",++sequence).put("seconds",seconds).put("duration",duration).put("running",running).put("frozen",frozen).put("selected",selected).put("uncertain",uncertain).put("modelUpdates",modelUpdates).put("acceptedUpdates",acceptedUpdates).put("modelMs",modelMs).put("backend",model.backend).put("memoryFrames",memories()).put("flow",motion==null?"not initialized":motion.method).put("flowQuality",motion==null?0:motion.quality).put("runId",runId);
   if(current!=null){Bitmap rendered=whole!=null?whole.render(current):jointActive&&lastJoint!=null?composeJoint():compose(current,uncertain?null:overlay,motion==null?lastOverlayX:motion.dx,motion==null?lastOverlayY:motion.dy);try{value.put("image",encode(rendered)).put("width",current.getWidth()).put("height",current.getHeight());if(recorder!=null&&running)try{recorder.add(rendered,seconds);}catch(Exception error){exportError=error.toString();finishRecording();}}finally{rendered.recycle();}}
   value.put("sourceFrames",sourceFrames).put("stableFrames",stableFrames).put("adaptive",cadence!=null).put("resultReady",resultFile!=null).put("exportError",exportError).put("processingMode",kind.equals("camera")?"native-camera":accuracyFirst?"accuracy":"live");snapshot=value.toString();
  }catch(Throwable error){try{snapshot=new JSONObject().put("state","error").put("detail",error.toString()).toString();}catch(JSONException ignored){}}
 }
 private void saveReport(){try(FileOutputStream out=new FileOutputStream(new File(context.getFilesDir(),"native-last-run.json"))){out.write(diagnostics().toString(2).getBytes("UTF-8"));}catch(Exception ignored){}}
 private void finishRecording(){if(recorder!=null){NativeRecorder old=recorder;recorder=null;try{old.close();if(exportError.isEmpty())resultFile=old.file;}catch(Exception error){exportError=error.toString();}}}
 private void releaseSource(){if(preview!=null){preview.close();preview=null;}finishRecording();resultFile=null;if(video!=null){video.close();video=null;}if(camera!=null){camera.close();camera=null;}if(current!=null){current.recycle();current=null;}}
 public void close(){ticker.shutdownNow();worker.execute(()->{running=false;releaseSource();clearTarget();if(joint!=null)joint.close();});}
}
