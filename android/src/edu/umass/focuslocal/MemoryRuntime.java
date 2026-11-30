package edu.umass.focuslocal;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import java.io.*;
import java.nio.*;
import java.nio.channels.FileChannel;
import java.util.*;
import ai.onnxruntime.*;

/** STRIDE distilled EdgeTAM memory encoder + attention; all calls use the inference thread. */
public final class MemoryRuntime implements AutoCloseable {
 private final StrideGraph encoder;
 private final OrtEnvironment environment=OrtEnvironment.getEnvironment();
 private final OrtSession attention;
 private final float[] spatialPos,temporalPos;
 private final ByteBuffer rawNchw=LocalModel.buffer(64*64*256),maskInput=LocalModel.buffer(1024*1024),memoryOutput=LocalModel.buffer(512*64),conditioned=LocalModel.buffer(64*64*256);
 private Entry anchor;
 private final ArrayList<Entry> recent=new ArrayList<>();
 private int frame=0;
 public long attentionMs=0,encodingMs=0;
 public boolean updated=false;
 public String updateReason="not initialized";
 private static final class Entry {
  final int frame;final float[] features,pointer,descriptor;final int area;
  Entry(int frame,float[] features,float[] pointer,float[] descriptor,int area){this.frame=frame;this.features=features;this.pointer=pointer;this.descriptor=descriptor;this.area=area;}
 }
 private static float[] floats(Context c,String name)throws IOException{
  try(InputStream in=c.getAssets().open(name);ByteArrayOutputStream bytes=new ByteArrayOutputStream()){byte[] buffer=new byte[8192];int n;while((n=in.read(buffer))!=-1)bytes.write(buffer,0,n);FloatBuffer f=ByteBuffer.wrap(bytes.toByteArray()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();float[] values=new float[f.remaining()];f.get(values);return values;}
 }
 public MemoryRuntime(Context c)throws IOException,OrtException{
  spatialPos=floats(c,"spatial_positions.bin");temporalPos=floats(c,"temporal_positions.bin");
  encoder=new StrideGraph(c,"memory_encoder",new String[]{"raw_nchw","mask_probability"},new long[][]{{1,256,64,64},{1,1,1024,1024}},new String[]{"stored"},new long[][]{{1,512,64}});
  try {attention=StrideGraph.open(c,"memory_attention");} catch (IOException|OrtException|RuntimeException error) {encoder.close();throw error;}

 }
 public boolean initialized(){return anchor!=null;}
 public void reset(){anchor=null;recent.clear();frame=0;updated=false;updateReason="reset";}
 private ArrayList<Entry> readBank(){
  ArrayList<Entry> bank=new ArrayList<>();if(anchor!=null)bank.add(anchor);
  // EdgeTAM conditioning frame plus six recent reliable non-conditioning frames.
  for(Entry entry:recent)bank.add(entry);
  return bank;
 }
 public int size(){return readBank().size();}
 public ByteBuffer condition(ByteBuffer raw)throws OrtException{
  if(anchor==null)throw new IllegalStateException("Confirm a target before memory tracking");frame++;
  long start=android.os.SystemClock.elapsedRealtime();ArrayList<Entry> bank=readBank();int n=bank.size();float[] memory=new float[n*512*64],positions=new float[memory.length],pointers=new float[n*256];
  for(int i=0;i<n;i++){Entry e=bank.get(i);System.arraycopy(e.features,0,memory,i*32768,32768);System.arraycopy(e.pointer,0,pointers,i*256,256);int t=e==anchor?6:Math.min(5,Math.max(0,frame-e.frame-1));for(int j=0;j<32768;j++)positions[i*32768+j]=spatialPos[j]+temporalPos[t*64+j%64];}
  return attend(raw,memory,positions,pointers,start);
 }
 ByteBuffer attend(ByteBuffer raw,float[] memory,float[] positions,float[] pointers,long start)throws OrtException{
  int n=memory.length/(512*64);
  raw.rewind();Map<String,OnnxTensor> inputs=new HashMap<>();
  try{
   inputs.put("image_features",OnnxTensor.createTensor(environment,raw.asFloatBuffer(),new long[]{1,64,64,256}));
   inputs.put("spatial_memory",OnnxTensor.createTensor(environment,FloatBuffer.wrap(memory),new long[]{n,512,64}));
   inputs.put("spatial_positions",OnnxTensor.createTensor(environment,FloatBuffer.wrap(positions),new long[]{n,512,64}));
   inputs.put("object_pointers",OnnxTensor.createTensor(environment,FloatBuffer.wrap(pointers),new long[]{pointers.length/64,64}));
   try(OrtSession.Result result=attention.run(inputs)){FloatBuffer output=((OnnxTensor)result.get(0)).getFloatBuffer();conditioned.rewind();conditioned.asFloatBuffer().put(output);conditioned.rewind();}
  }finally{for(OnnxTensor tensor:inputs.values())tensor.close();attentionMs=android.os.SystemClock.elapsedRealtime()-start;}
  return conditioned;
 }
 void positions(float[] to,int offset,int t){
  for(int i=0;i<32768;i++)to[offset+i]=spatialPos[i]+temporalPos[t*64+i%64];
 }
 private static double similarity(float[] a,float[] b){double dot=0,aa=0,bb=0;for(int i=0;i<a.length;i++){dot+=a[i]*b[i];aa+=a[i]*a[i];bb+=b[i]*b[i];}return dot/Math.sqrt(Math.max(1e-20,aa*bb));}
 public void remember(ByteBuffer raw,ByteBuffer maskLogits,ByteBuffer objectPointer,float score,float objectLogit,boolean initial){
  remember(raw,maskLogits,objectPointer,score,objectLogit,initial,true);
 }
 public void remember(ByteBuffer raw,ByteBuffer maskLogits,ByteBuffer objectPointer,float score,float objectLogit,boolean initial,boolean commit){
  updated=false;encodingMs=0;raw.rewind();FloatBuffer features=raw.asFloatBuffer();maskLogits.rewind();float[] logits=new float[65536];maskLogits.asFloatBuffer().get(logits);int area=0;for(float v:logits)if(v>0)area++;
  if(objectLogit<=0||area<30||(!initial&&score<.5f)){updateReason="occluded or low confidence: protected bank";return;}
  float[] descriptor=new float[256];int samples=0;
  for(int p=0;p<4096;p++)if(logits[(p/64*4+2)*256+(p%64*4+2)]>0){for(int c=0;c<256;c++)descriptor[c]+=features.get(p*256+c);samples++;}
  if(samples>0)for(int c=0;c<256;c++)descriptor[c]/=samples;
  if(!initial&&anchor!=null&&(similarity(descriptor,anchor.descriptor)<.35||area<anchor.area*.08||area>anchor.area*6)){updateReason="anchor consistency rejected update";return;}
  if(!commit){updateReason="candidate pending acceptance";return;}
  long start=android.os.SystemClock.elapsedRealtime();rawNchw.rewind();for(int c=0;c<256;c++)for(int p=0;p<4096;p++)rawNchw.putFloat(features.get(p*256+c));rawNchw.rewind();maskInput.rewind();
  for(int y=0;y<1024;y++)for(int x=0;x<1024;x++){
   float fy=(y+.5f)*.25f-.5f,fx=(x+.5f)*.25f-.5f;int iy=(int)Math.floor(fy),ix=(int)Math.floor(fx);float wy=fy-iy,wx=fx-ix;int y0=Math.max(0,Math.min(255,iy)),y1=Math.max(0,Math.min(255,iy+1)),x0=Math.max(0,Math.min(255,ix)),x1=Math.max(0,Math.min(255,ix+1));
   float v=(1-wy)*((1-wx)*logits[y0*256+x0]+wx*logits[y0*256+x1])+wy*((1-wx)*logits[y1*256+x0]+wx*logits[y1*256+x1]);maskInput.putFloat(initial?(v>0?1f:0f):(float)(1/(1+Math.exp(-v))));
  }
  maskInput.rewind();memoryOutput.rewind();encoder.run(new ByteBuffer[]{rawNchw,maskInput},new ByteBuffer[]{memoryOutput});float[] memory=new float[32768],pointer=new float[256];memoryOutput.rewind();memoryOutput.asFloatBuffer().get(memory);objectPointer.rewind();objectPointer.asFloatBuffer().get(pointer);Entry entry=new Entry(frame,memory,pointer,descriptor,area);
  if(initial){reset();anchor=entry;}else{recent.add(entry);if(recent.size()>6)recent.remove(0);}
  updated=true;updateReason=initial?"initial target anchored":"reliable frame stored";encodingMs=android.os.SystemClock.elapsedRealtime()-start;
 }
 public void close(){encoder.close();try{attention.close();}catch(OrtException ignored){}}
}
