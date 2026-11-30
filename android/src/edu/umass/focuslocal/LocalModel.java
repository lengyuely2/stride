package edu.umass.focuslocal;

import android.content.Context;
import ai.onnxruntime.OrtException;
import android.graphics.Bitmap;
import android.util.Log;
import java.io.*;
import java.nio.*;
import java.util.*;

/** Offline EdgeTAM with transactional temporal-memory updates. */
public final class LocalModel implements AutoCloseable {
 private StrideGraph encoder, singleDecoder, pairDecoder;
 public final String backend="STRIDE distilled EdgeTAM / ONNX Runtime CPU FP32", gpuError="";
 private MemoryRuntime memory;
 private long sequence=0,pending=0;
 private float pendingScore,pendingLogit;
 public int memorySize(){return memory.size();}
 public void resetTracking(){pending=0;memory.reset();}
 public boolean acceptMemory(long token){
  if(token==0||token!=pending)return false;
  pending=0;
  memory.remember(raw,maskOutput,pointerOutput,pendingScore,pendingLogit,false);
  return memory.updated;
 }
 private final ByteBuffer image=buffer(1024*1024*3);
 final ByteBuffer raw=buffer(64*64*256), initialFeatures=buffer(64*64*256);
 final ByteBuffer high1=buffer(32*256*256), high2=buffer(64*128*128);
 private final ByteBuffer maskOutput=buffer(256*256), scoreOutput=buffer(1), pointerOutput=buffer(256), objectOutput=buffer(1);
 private final ByteBuffer[] encoderResults={raw,high1,high2,initialFeatures};
 private final ByteBuffer[] decoderResults={maskOutput,scoreOutput,pointerOutput,objectOutput};
 private final ByteBuffer[] coords={buffer(2),buffer(4)}, labels={buffer(1),buffer(2)};
 public static ByteBuffer buffer(int floats){return ByteBuffer.allocateDirect(floats*4).order(ByteOrder.nativeOrder());}

 private StrideGraph decoder(Context context, int points) throws IOException, OrtException {
  return new StrideGraph(context, points==1?"decoder_single":"decoder_pair",
      new String[]{"features","high1","high2","coords","labels"},
      new long[][]{{1,64,64,256},{1,32,256,256},{1,64,128,128},{1,points,2},{1,points}},
      new String[]{"mask","score","pointer","object_logit"}, new long[][]{{1,1,256,256},{1},{1,256},{1,1}});
 }

 public LocalModel(Context context)throws IOException{
  try{
   encoder=new StrideGraph(context,"encoder",new String[]{"rgb"},new long[][]{{1,1024,1024,3}},
       new String[]{"raw","high1","high2","initial"},new long[][]{{1,64,64,256},{1,32,256,256},{1,64,128,128},{1,64,64,256}});
   singleDecoder=decoder(context,1);
   pairDecoder=decoder(context,2);
   memory=new MemoryRuntime(context);
  }catch(IOException|OrtException|RuntimeException error){close();throw new IOException("Could not load STRIDE model",error);}
  Log.i("FocusLocal","BACKEND "+backend);
 }
 public static final class Result {
  public final boolean[] mask;public final float score;public final long milliseconds;
  public boolean memoryRead=false,memoryStored=false;public int memoryFrames=0;public long attentionMs=0,memoryEncodingMs=0;public String memoryStatus="not used";
  public long memoryToken=0;
  Result(boolean[] mask,float score,long ms){this.mask=mask;this.score=score;milliseconds=ms;}
  public int area(){int n=0;for(boolean b:mask)if(b)n++;return n;}
  public float[] center(){float x=0,y=0,n=0;for(int i=0;i<mask.length;i++)if(mask[i]){x+=i%256;y+=i/256;n++;}return n>0?new float[]{x/n/256,y/n/256}:new float[]{.5f,.5f};}
 }
 public Result segment(Bitmap bitmap,float x,float y){
  return segment(bitmap,x,y,x,y);
 }
 public Result segment(Bitmap bitmap,float x,float y,float x2,float y2){
  return segment(bitmap,x,y,x2,y2,"");
 }
 public Result segment(Bitmap bitmap,float x,float y,float x2,float y2,String temporal){
  return segment(bitmap,x,y,x2,y2,temporal,false);
 }
 public Result segment(Bitmap bitmap,float x,float y,float x2,float y2,String temporal,boolean box){
  pending=0;sequence++;
  boolean initial=temporal.equals("start"),tracking=temporal.equals("next"),recovering=temporal.equals("recover");if(initial)memory.reset();if((tracking||recovering)&&!memory.initialized())throw new IllegalStateException("Target memory has not been initialized");
  long start=android.os.SystemClock.elapsedRealtime();
  encodeFrame(bitmap);
  boolean single=tracking||(!box && x==x2 && y==y2);
  ByteBuffer xy=coords[single?0:1], lbl=labels[single?0:1];
  xy.rewind();lbl.rewind();
  xy.putFloat(tracking?0:x).putFloat(tracking?0:y);
  lbl.putFloat(tracking?-1:box?2:1);
  if(!single){xy.putFloat(x2).putFloat(y2);lbl.putFloat(box?3:1);}
  ByteBuffer pix=initialFeatures;
  if(tracking)try{pix=memory.condition(raw);}catch(OrtException error){throw new IllegalStateException("Memory attention failed",error);}
  (single?singleDecoder:pairDecoder).run(new ByteBuffer[]{pix,high1,high2,xy,lbl},decoderResults);
  ByteBuffer maskData=maskOutput,scoreData=scoreOutput,objectData=objectOutput;
  maskData.rewind();scoreData.rewind();objectData.rewind();
  float objectLogit=objectData.getFloat();boolean present=objectLogit>0;float score=scoreData.getFloat();
  boolean[] mask=new boolean[256*256];for(int i=0;i<mask.length;i++)mask[i]=maskData.getFloat()>0&&present;
  if(initial||tracking||recovering)memory.remember(raw,maskData,pointerOutput,score,objectLogit,initial,initial);
  if((tracking||recovering)&&memory.updateReason.equals("candidate pending acceptance")){pending=sequence;pendingScore=score;pendingLogit=objectLogit;}
  Result result=new Result(mask,score,android.os.SystemClock.elapsedRealtime()-start);result.memoryToken=pending;result.memoryRead=tracking;result.memoryStored=(initial||tracking)&&memory.updated;result.memoryFrames=memory.size();result.attentionMs=tracking?memory.attentionMs:0;result.memoryEncodingMs=(initial||tracking)?memory.encodingMs:0;result.memoryStatus=memory.updateReason;return result;
 }
 void encodeFrame(Bitmap bitmap){
  Bitmap scaled=Bitmap.createScaledBitmap(bitmap,1024,1024,true);
  int[] pixels=new int[1024*1024];scaled.getPixels(pixels,0,1024,0,0,1024,1024);
  image.rewind();for(int p:pixels){image.putFloat(((p>>16)&255)/255f);image.putFloat(((p>>8)&255)/255f);image.putFloat((p&255)/255f);}image.rewind();
  if(scaled!=bitmap)scaled.recycle();
  encoder.run(new ByteBuffer[]{image},encoderResults);
 }
 MemoryRuntime temporalModel(){return memory;}
 public static boolean duplicate(Result a,Result b){int intersection=0,union=0;for(int i=0;i<a.mask.length;i++){if(a.mask[i]&&b.mask[i])intersection++;if(a.mask[i]||b.mask[i])union++;}return union>0&&intersection/(float)union>.8f;}
 public void close(){
  if(memory!=null)memory.close();
  if(pairDecoder!=null)pairDecoder.close();
  if(singleDecoder!=null)singleDecoder.close();
  if(encoder!=null)encoder.close();
 }
}
