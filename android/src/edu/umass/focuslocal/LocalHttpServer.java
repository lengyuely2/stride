package edu.umass.focuslocal;
import android.content.Context;
import android.graphics.*;
import android.media.MediaMetadataRetriever;
import android.os.Build;
import android.util.Log;
import org.json.JSONObject;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicBoolean;

/** Loopback-only HTTP bridge. Camera/video frames never leave this tablet. */
public final class LocalHttpServer implements AutoCloseable {
 private final Context context;
 private final ServerSocket socket;
 private final ExecutorService clients=Executors.newFixedThreadPool(4),inference=Executors.newSingleThreadExecutor();
 private final AtomicBoolean occupied=new AtomicBoolean();
 private volatile boolean running=true;
 private volatile String modelState="loading",modelError="";
 private LocalModel model;
 private NativeSession nativeSession;
 private final File video;
 public LocalHttpServer(Context context)throws IOException{
  this.context=context;socket=new ServerSocket();socket.setReuseAddress(true);socket.bind(new InetSocketAddress(InetAddress.getByName("127.0.0.1"),8765));
  video=new File(context.getFilesDir(),"pepper-cans-original-v1.mp4");
  android.util.AtomicFile sample=new android.util.AtomicFile(video);
  if(!video.isFile()){FileOutputStream out=sample.startWrite();try(InputStream in=context.getAssets().open("test.mp4")){copy(in,out,Long.MAX_VALUE);sample.finishWrite(out);}catch(IOException error){sample.failWrite(out);throw error;}}
 }
 public void start(){
  inference.execute(()->{try{model=new LocalModel(context);nativeSession=new NativeSession(context,model,inference);modelState="ready";}catch(Throwable e){modelError=e.toString();modelState="error";Log.e("FocusLocal","Model load",e);}});
  new Thread(()->{while(running)try{Socket client=socket.accept();client.setSoTimeout(5000);clients.execute(()->handle(client));}catch(IOException e){if(running)Log.e("FocusLocal","Accept",e);}},"Focus-loopback").start();
 }
 private static String line(InputStream in)throws IOException{ByteArrayOutputStream out=new ByteArrayOutputStream();int n;while((n=in.read())!=-1){if(n=='\n')break;if(n!='\r')out.write(n);if(out.size()>8192)throw new IOException("Header too long");}return out.toString("US-ASCII");}
 private static void copy(InputStream in,OutputStream out,long limit)throws IOException{byte[] bytes=new byte[32768];while(limit>0){int n=in.read(bytes,0,(int)Math.min(bytes.length,limit));if(n<0)break;out.write(bytes,0,n);limit-=n;}}
 private static void header(OutputStream out,int code,String type,long length,String extra)throws IOException{String reason=code==200?"OK":code==206?"Partial Content":"Request Failed";String data="HTTP/1.1 "+code+" "+reason+"\r\nContent-Type: "+type+"\r\nContent-Length: "+length+"\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nPermissions-Policy: camera=(self), microphone=()\r\n"+extra+"\r\n";out.write(data.getBytes(StandardCharsets.US_ASCII));}
 private static void respond(OutputStream out,int code,String type,byte[] data)throws IOException{header(out,code,type,data.length,"");out.write(data);out.flush();}
 private static void json(OutputStream out,int code,JSONObject data)throws IOException{respond(out,code,"application/json; charset=utf-8",data.toString().getBytes(StandardCharsets.UTF_8));}
 private void handle(Socket client){try(Socket connection=client){connection.setSoTimeout(20000);InputStream in=connection.getInputStream();OutputStream out=connection.getOutputStream();String first=line(in);String[] request=first.split(" ");if(request.length<2)return;String method=request[0];URI uri=URI.create(request[1]);String path=uri.getPath();Map<String,String> headers=new HashMap<>();String value;while(!(value=line(in)).isEmpty()){int colon=value.indexOf(':');if(colon>0)headers.put(value.substring(0,colon).toLowerCase(Locale.ROOT),value.substring(colon+1).trim());}
   String host=headers.getOrDefault("host","");String origin=headers.get("origin");
   if(!(host.equals("localhost:8765")||host.equals("127.0.0.1:8765"))||(origin!=null&&!origin.equals("http://localhost:8765")&&!origin.equals("http://127.0.0.1:8765"))){json(out,403,new JSONObject().put("error","Local origin required"));return;}
   if(method.equals("GET")&&path.equals("/api/status")){json(out,200,new JSONObject().put("state",modelState).put("error",modelError).put("device",Build.MODEL).put("local",true).put("backend",model==null?"loading":model.backend).put("gpuError",model==null?"":model.gpuError));return;}
   if(path.startsWith("/api/native/")){
    if(!modelState.equals("ready")){json(out,503,new JSONObject().put("error",modelState.equals("error")?modelError:"Native model loading"));return;}
    try{
     if(method.equals("GET")&&path.equals("/api/native/result.mp4")){File result=nativeSession.resultFile();if(result==null){json(out,404,new JSONObject().put("error","Native result is not ready"));return;}serveVideo(out,headers,result,query(uri).containsKey("download"));return;}
     if(method.equals("GET")&&path.equals("/api/native/state")){Map<String,String> query=query(uri);json(out,200,nativeSession.snapshot(Long.parseLong(query.getOrDefault("after","-1"))));return;}
     if(method.equals("GET")&&path.equals("/api/native/diagnostics")){json(out,200,inference.submit(()->nativeSession.diagnostics()).get());return;}
     if(method.equals("POST")&&path.equals("/api/native/source")){
      Map<String,String> query=query(uri);String kind=query.getOrDefault("kind","test"),name=query.getOrDefault("name",kind.equals("test")?"pepper-cans.mp4":"Camera2");File source=video;
      if(kind.equals("upload")){long length=Long.parseLong(headers.getOrDefault("content-length","0"));if(length<1||length>512L*1024*1024)throw new IOException("Video must be below 512 MiB");File temporary=new File(context.getFilesDir(),"native-upload-"+System.nanoTime()+".mp4");try(OutputStream file=new FileOutputStream(temporary)){copyExact(in,file,length);}source=temporary;}
      else if(!kind.equals("test")&&!kind.equals("camera"))throw new IllegalArgumentException("Unknown native source");
      final File selectedSource=source;final String sourceKind=kind.equals("camera")?"camera":"video";json(out,200,inference.submit(()->nativeSession.source(sourceKind,selectedSource,name)).get());return;
     }
     if(method.equals("POST")&&path.equals("/api/native/control")){int length=Integer.parseInt(headers.getOrDefault("content-length","0"));if(length<1||length>8192)throw new IOException("Invalid native command");byte[] body=new byte[length];new DataInputStream(in).readFully(body);JSONObject command=new JSONObject(new String(body,StandardCharsets.UTF_8));json(out,200,inference.submit(()->nativeSession.control(command)).get());return;}
     json(out,404,new JSONObject().put("error","Unknown native endpoint"));return;
    }catch(Exception failure){Throwable cause=failure instanceof ExecutionException?failure.getCause():failure;json(out,400,new JSONObject().put("error",String.valueOf(cause)));return;}
   }
   if(method.equals("POST")&&(path.equals("/api/segment")||path.equals("/api/memory/accept"))){json(out,410,new JSONObject().put("error","Browser tracking has been replaced by Android native tracking. Refresh the page."));return;}
   if(method.equals("POST")&&path.equals("/api/memory/accept")){
    if(!modelState.equals("ready")){json(out,503,new JSONObject().put("error","Model not ready"));return;}
    int length=Integer.parseInt(headers.getOrDefault("content-length","0"));
    if(length<1||length>32){json(out,400,new JSONObject().put("error","Invalid memory token"));return;}
    if(!occupied.compareAndSet(false,true)){json(out,409,new JSONObject().put("error","Inference busy"));return;}
    try{byte[] body=new byte[length];new DataInputStream(in).readFully(body);long token=Long.parseLong(new String(body,StandardCharsets.US_ASCII));boolean stored=inference.submit(()->model.acceptMemory(token)).get();json(out,200,new JSONObject().put("stored",stored));}finally{occupied.set(false);}return;
   }
   if(method.equals("POST")&&path.equals("/api/segment")){
    if(!modelState.equals("ready")){json(out,503,new JSONObject().put("error",modelState.equals("error")?modelError:"模型正在加载"));return;}
    int length=Integer.parseInt(headers.getOrDefault("content-length","0"));if(length<1||length>8*1024*1024){json(out,413,new JSONObject().put("error","Invalid camera frame size"));return;}
    if(!occupied.compareAndSet(false,true)){json(out,409,new JSONObject().put("error","上一帧仍在处理中"));return;}
    try{
     byte[] body=new byte[length];new DataInputStream(in).readFully(body);Map<String,String> query=new HashMap<>();if(uri.getRawQuery()!=null)for(String part:uri.getRawQuery().split("&")){String[] pair=part.split("=",2);if(pair.length==2)query.put(pair[0],pair[1]);}
     float x=Float.parseFloat(query.getOrDefault("x","0.5")),y=Float.parseFloat(query.getOrDefault("y","0.5"));if(!Float.isFinite(x)||!Float.isFinite(y)||x<0||x>1||y<0||y>1)throw new IOException("Invalid point");
     float x2=Float.parseFloat(query.getOrDefault("x2",Float.toString(x))),y2=Float.parseFloat(query.getOrDefault("y2",Float.toString(y)));if(!Float.isFinite(x2)||!Float.isFinite(y2)||x2<0||x2>1||y2<0||y2>1)throw new IOException("Invalid second point");
     Future<JSONObject> result=inference.submit(()->{Bitmap image=BitmapFactory.decodeByteArray(body,0,body.length);if(image==null)throw new IOException("不能读取相机或视频帧");if(image.getWidth()>1920||image.getHeight()>1920){image.recycle();throw new IOException("Frame exceeds 1920 pixels");}try{LocalModel.Result mask=model.segment(image,x,y,x2,y2,query.getOrDefault("temporal",""));int[] colors=new int[65536];for(int i=0;i<colors.length;i++)colors[i]=mask.mask[i]?0x886CEB8B:0;Bitmap overlay=Bitmap.createBitmap(colors,256,256,Bitmap.Config.ARGB_8888);ByteArrayOutputStream bytes=new ByteArrayOutputStream();overlay.compress(Bitmap.CompressFormat.PNG,100,bytes);overlay.recycle();float[] center=mask.center();return new JSONObject().put("mask","data:image/png;base64,"+android.util.Base64.encodeToString(bytes.toByteArray(),android.util.Base64.NO_WRAP)).put("area",mask.area()).put("ms",mask.milliseconds).put("cx",center[0]).put("cy",center[1]).put("score",mask.score).put("backend",model.backend).put("memoryRead",mask.memoryRead).put("memoryStored",mask.memoryStored).put("memoryFrames",mask.memoryFrames).put("attentionMs",mask.attentionMs).put("memoryEncodingMs",mask.memoryEncodingMs).put("memoryStatus",mask.memoryStatus).put("memoryToken",mask.memoryToken);}finally{image.recycle();}});
     try{json(out,200,result.get());}catch(ExecutionException error){json(out,500,new JSONObject().put("error",String.valueOf(error.getCause())));}
    }finally{occupied.set(false);}return;
   }
   if(!method.equals("GET")){json(out,405,new JSONObject().put("error","Unsupported request"));return;}
   if(path.equals("/test.mp4")){long start=0,end=video.length()-1;String range=headers.get("range");if(range!=null&&range.startsWith("bytes=")){String[] split=range.substring(6).split("-",2);start=Long.parseLong(split[0]);if(split.length>1&&!split[1].isEmpty())end=Math.min(end,Long.parseLong(split[1]));}if(start<0||end<start||start>=video.length()){respond(out,416,"text/plain",new byte[0]);return;}long count=end-start+1;header(out,range==null?200:206,"video/mp4",count,"Accept-Ranges: bytes\r\n"+(range==null?"":"Content-Range: bytes "+start+"-"+end+"/"+video.length()+"\r\n"));try(RandomAccessFile file=new RandomAccessFile(video,"r")){file.seek(start);byte[] buffer=new byte[32768];while(count>0){int n=file.read(buffer,0,(int)Math.min(count,buffer.length));if(n<0)break;out.write(buffer,0,n);count-=n;}}return;}
   if(path.equals("/api/first-frame")){MediaMetadataRetriever reader=new MediaMetadataRetriever();reader.setDataSource(video.getAbsolutePath());Bitmap image=reader.getScaledFrameAtTime(0,MediaMetadataRetriever.OPTION_CLOSEST,960,540);reader.release();ByteArrayOutputStream bytes=new ByteArrayOutputStream();image.compress(Bitmap.CompressFormat.JPEG,90,bytes);image.recycle();respond(out,200,"image/jpeg",bytes.toByteArray());return;}
   String asset=path.equals("/")?"index.html":path.substring(1);if(!Arrays.asList("index.html","style.css","app.js","opencv.js","motion-tracker.js").contains(asset)){respond(out,404,"text/plain","Not found".getBytes(StandardCharsets.UTF_8));return;}
   try(InputStream data=context.getAssets().open("web/"+asset)){ByteArrayOutputStream bytes=new ByteArrayOutputStream();copy(data,bytes,Long.MAX_VALUE);respond(out,200,asset.endsWith("css")?"text/css":asset.endsWith("js")?"application/javascript":"text/html; charset=utf-8",bytes.toByteArray());}
  }catch(Throwable e){Log.e("FocusLocal","Local request",e);}}
 private static Map<String,String> query(URI uri)throws Exception{Map<String,String> result=new HashMap<>();if(uri.getRawQuery()!=null)for(String part:uri.getRawQuery().split("&")){String[] pair=part.split("=",2);if(pair.length==2)result.put(URLDecoder.decode(pair[0],"UTF-8"),URLDecoder.decode(pair[1],"UTF-8"));}return result;}
 private static void serveVideo(OutputStream out,Map<String,String> headers,File file,boolean download)throws IOException{long start=0,end=file.length()-1;String range=headers.get("range");if(range!=null&&range.startsWith("bytes=")){String[] bounds=range.substring(6).split("-",2);start=Long.parseLong(bounds[0]);if(bounds.length>1&&!bounds[1].isEmpty())end=Math.min(end,Long.parseLong(bounds[1]));}if(start<0||end<start||start>=file.length()){respond(out,416,"text/plain",new byte[0]);return;}long length=end-start+1;header(out,range==null?200:206,"video/mp4",length,(download?"Content-Disposition: attachment; filename=focus-native-result.mp4\r\n":"")+"Accept-Ranges: bytes\r\n"+(range==null?"":"Content-Range: bytes "+start+"-"+end+"/"+file.length()+"\r\n"));try(RandomAccessFile input=new RandomAccessFile(file,"r")){input.seek(start);byte[] bytes=new byte[32768];while(length>0){int count=input.read(bytes,0,(int)Math.min(length,bytes.length));if(count<0)break;out.write(bytes,0,count);length-=count;}}}
 private static void copyExact(InputStream in,OutputStream out,long length)throws IOException{byte[] bytes=new byte[65536];while(length>0){int n=in.read(bytes,0,(int)Math.min(length,bytes.length));if(n<0)throw new EOFException("Video upload was interrupted");out.write(bytes,0,n);length-=n;}}
 public void close(){running=false;try{socket.close();}catch(IOException ignored){}clients.shutdownNow();if(nativeSession!=null)nativeSession.close();inference.execute(()->{if(model!=null)model.close();});inference.shutdown();}
}
