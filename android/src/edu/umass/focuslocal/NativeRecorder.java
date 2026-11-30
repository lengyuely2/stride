package edu.umass.focuslocal;
import android.graphics.*;
import android.media.*;
import java.io.*;
import java.nio.ByteBuffer;

/** MP4 export belongs to Android as well; source PTS drive the encoded timeline. */
public final class NativeRecorder implements AutoCloseable {
 public final File file;private final MediaCodec codec;private final MediaMuxer muxer;private boolean started=false;private int track=-1;private long firstUs=-1,lastUs=-1;
 private final int W,H;
 private final long intervalUs,audioStartUs;
 private MediaExtractor audio;private MediaFormat audioFormat;private ByteBuffer audioBuffer;private int audioTrack=-1;
 private final MediaCodec.BufferInfo audioInfo=new MediaCodec.BufferInfo();
 public NativeRecorder(File file)throws IOException{this(file,10);}
 public NativeRecorder(File file,int fps)throws IOException{this(file,fps,640,360,null,0);}
 public NativeRecorder(File file,int fps,int width,int height,File source,double at)throws IOException{
  double scale=Math.min(1,640.0/Math.max(width,height));W=Math.max(2,2*(int)Math.round(width*scale/2));H=Math.max(2,2*(int)Math.round(height*scale/2));intervalUs=Math.round(1e6/fps);audioStartUs=Math.round(at*1e6);
  this.file=file;codec=MediaCodec.createEncoderByType("video/avc");MediaFormat format=MediaFormat.createVideoFormat("video/avc",W,H);format.setInteger(MediaFormat.KEY_COLOR_FORMAT,MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible);format.setInteger(MediaFormat.KEY_BIT_RATE,1_200_000);format.setInteger(MediaFormat.KEY_FRAME_RATE,fps);format.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL,2);codec.configure(format,null,null,MediaCodec.CONFIGURE_FLAG_ENCODE);codec.start();muxer=new MediaMuxer(file.getAbsolutePath(),MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
  if(source!=null){MediaExtractor read=new MediaExtractor();try{
   read.setDataSource(source.getAbsolutePath());
   for(int i=0;i<read.getTrackCount();i++){MediaFormat f=read.getTrackFormat(i);if(!f.getString(MediaFormat.KEY_MIME).startsWith("audio/"))continue;
    read.selectTrack(i);read.seekTo(audioStartUs,MediaExtractor.SEEK_TO_PREVIOUS_SYNC);
    while(read.getSampleTime()>=0&&read.getSampleTime()<audioStartUs)read.advance();
    audioFormat=f;audioBuffer=ByteBuffer.allocateDirect(Math.max(262144,f.containsKey(MediaFormat.KEY_MAX_INPUT_SIZE)?f.getInteger(MediaFormat.KEY_MAX_INPUT_SIZE):0));audio=read;break;
   }
  }finally{if(audio==null)read.release();}}
 }
 private void copyAudioUntil(long targetUs){
  if(audioTrack<0||audio==null)return;
  while(audio.getSampleTime()>=0&&audio.getSampleTime()-audioStartUs<=targetUs){
   audioBuffer.clear();int n=audio.readSampleData(audioBuffer,0);if(n<0)break;
   int flags=(audio.getSampleFlags()&MediaExtractor.SAMPLE_FLAG_SYNC)!=0?MediaCodec.BUFFER_FLAG_KEY_FRAME:0;
   audioInfo.set(0,n,audio.getSampleTime()-audioStartUs,flags);muxer.writeSampleData(audioTrack,audioBuffer,audioInfo);audio.advance();
  }
 }
 public void add(Bitmap frame,double seconds)throws Exception{
  long time=Math.round(seconds*1e6);if(firstUs<0)firstUs=time;time-=firstUs;if(time<=lastUs)return;drain(false);int index=codec.dequeueInputBuffer(10000);if(index<0){drain(false);index=codec.dequeueInputBuffer(500000);if(index<0)throw new IOException("Video encoder stopped accepting frames");}
  Bitmap scaled=Bitmap.createScaledBitmap(frame,W,H,true);int[] pixels=new int[W*H];scaled.getPixels(pixels,0,W,0,0,W,H);if(scaled!=frame)scaled.recycle();
  try(Image image=codec.getInputImage(index)){if(image==null)throw new IOException("Encoder YUV input unavailable");Image.Plane[] planes=image.getPlanes();for(int p=0;p<3;p++){ByteBuffer buffer=planes[p].getBuffer();int base=buffer.position(),width=p==0?W:W/2,height=p==0?H:H/2;for(int y=0;y<height;y++)for(int x=0;x<width;x++){int pixel=pixels[(p==0?y:y*2)*W+(p==0?x:x*2)],r=(pixel>>16)&255,g=(pixel>>8)&255,b=pixel&255;int value=p==0?((66*r+129*g+25*b+128)>>8)+16:p==1?((-38*r-74*g+112*b+128)>>8)+128:((112*r-94*g-18*b+128)>>8)+128;buffer.put(base+y*planes[p].getRowStride()+x*planes[p].getPixelStride(),(byte)Math.max(0,Math.min(255,value)));}}}
  codec.queueInputBuffer(index,0,W*H*3/2,time,0);lastUs=time;drain(false);
 }
 private void drain(boolean end)throws Exception{
  MediaCodec.BufferInfo info=new MediaCodec.BufferInfo();long deadline=android.os.SystemClock.elapsedRealtime()+(end?2500:50);
  while(android.os.SystemClock.elapsedRealtime()<deadline){int index=codec.dequeueOutputBuffer(info,end?10000:0);if(index==MediaCodec.INFO_OUTPUT_FORMAT_CHANGED){track=muxer.addTrack(codec.getOutputFormat());if(audio!=null)try{audioTrack=muxer.addTrack(audioFormat);}catch(IllegalArgumentException unsupported){audio.release();audio=null;}muxer.start();started=true;continue;}if(index<0){if(!end)return;continue;}ByteBuffer buffer=codec.getOutputBuffer(index);if((info.flags&MediaCodec.BUFFER_FLAG_CODEC_CONFIG)!=0)info.size=0;if(info.size>0&&started){buffer.position(info.offset);buffer.limit(info.offset+info.size);muxer.writeSampleData(track,buffer,info);copyAudioUntil(info.presentationTimeUs);}boolean done=(info.flags&MediaCodec.BUFFER_FLAG_END_OF_STREAM)!=0;codec.releaseOutputBuffer(index,false);if(done)return;}
 }
 public void close(){try{int index=codec.dequeueInputBuffer(10000);if(index>=0){codec.queueInputBuffer(index,0,0,Math.max(0,lastUs+intervalUs),MediaCodec.BUFFER_FLAG_END_OF_STREAM);drain(true);}if(started)copyAudioUntil(lastUs+intervalUs-1);}catch(Exception e){throw new IllegalStateException("Could not finish MP4",e);}finally{try{codec.stop();}finally{codec.release();}try{if(started)muxer.stop();}finally{muxer.release();if(audio!=null)audio.release();}}}
}
