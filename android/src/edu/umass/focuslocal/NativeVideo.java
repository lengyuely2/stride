package edu.umass.focuslocal;
import android.graphics.*;
import android.media.*;
import java.io.*;
import java.nio.ByteBuffer;

/** Sequential hardware video decoding with presentation timestamps owned by Android. */
public final class NativeVideo implements AutoCloseable {
 public static final class Frame {public final Bitmap bitmap;public final double seconds;Frame(Bitmap b,double t){bitmap=b;seconds=t;}}
 private final MediaExtractor extractor=new MediaExtractor();private MediaCodec decoder;private boolean inputEnd=false,outputEnd=false;private long nextUs=0,lastUs=0,periodUs=100000;private boolean fixedRate;private final int rotation;private int maximumWidth;
 public final double duration;
 public NativeVideo(File source)throws IOException{
  this(source,1280);
 }
 public NativeVideo(File source,int maximumWidth)throws IOException{
  this.maximumWidth=maximumWidth;
  extractor.setDataSource(source.getAbsolutePath());MediaFormat format=null;
  for(int i=0;i<extractor.getTrackCount();i++){MediaFormat candidate=extractor.getTrackFormat(i);if(candidate.getString(MediaFormat.KEY_MIME).startsWith("video/")){format=candidate;extractor.selectTrack(i);break;}}
  if(format==null)throw new IOException("No video track found");duration=format.getLong(MediaFormat.KEY_DURATION)/1e6;rotation=format.containsKey("rotation-degrees")?format.getInteger("rotation-degrees"):0;
  String mime=format.getString(MediaFormat.KEY_MIME);format.setInteger(MediaFormat.KEY_COLOR_FORMAT,MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible);decoder=MediaCodec.createDecoderByType(mime);decoder.configure(format,null,null,0);decoder.start();
 }
 public void setMaximumWidth(int width){maximumWidth=width;}
 public void setSampleRate(int rate){
  fixedRate=true;periodUs=Math.round(1000000.0/rate);nextUs=lastUs+periodUs;
 }
 public Frame next()throws Exception{
  MediaCodec.BufferInfo info=new MediaCodec.BufferInfo();long deadline=android.os.SystemClock.elapsedRealtime()+15000;
  while(!outputEnd&&android.os.SystemClock.elapsedRealtime()<deadline){
   if(!inputEnd){int index=decoder.dequeueInputBuffer(1000);if(index>=0){ByteBuffer buffer=decoder.getInputBuffer(index);buffer.clear();int length=extractor.readSampleData(buffer,0);if(length<0){decoder.queueInputBuffer(index,0,0,0,MediaCodec.BUFFER_FLAG_END_OF_STREAM);inputEnd=true;}else{long time=extractor.getSampleTime();decoder.queueInputBuffer(index,0,length,time,0);extractor.advance();}}}
   int index=decoder.dequeueOutputBuffer(info,1000);if(index<0)continue;Bitmap bitmap=null;long time=info.presentationTimeUs;
   try{if(info.size>0&&time+(fixedRate?1000:0)>=nextUs){try(Image image=decoder.getOutputImage(index)){if(image==null)throw new IOException("Decoder did not provide YUV output");bitmap=NativeCamera.rgb(image,maximumWidth);}lastUs=time;nextUs=fixedRate?nextUs+Math.max(1,(time+1000-nextUs)/periodUs+1)*periodUs:time+100000;}
    if((info.flags&MediaCodec.BUFFER_FLAG_END_OF_STREAM)!=0)outputEnd=true;
   }finally{decoder.releaseOutputBuffer(index,false);}
   if(bitmap!=null){if(rotation!=0){Matrix matrix=new Matrix();matrix.postRotate(rotation);Bitmap oriented=Bitmap.createBitmap(bitmap,0,0,bitmap.getWidth(),bitmap.getHeight(),matrix,true);if(oriented!=bitmap)bitmap.recycle();bitmap=oriented;}return new Frame(bitmap,time/1e6);}
  }
  if(!outputEnd)throw new IOException("Native video decoder timed out");return null;
 }
 public void close(){if(decoder!=null){try{decoder.stop();}finally{decoder.release();decoder=null;}}extractor.release();}
}
