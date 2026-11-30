package edu.umass.focuslocal;

import android.app.*;
import android.os.*;
import android.content.*;
import android.graphics.*;
import android.net.Uri;
import android.provider.MediaStore;
import android.media.MediaMetadataRetriever;
import android.view.*;
import android.widget.*;
import android.util.Log;
import java.io.*;
import java.util.*;
import java.util.concurrent.*;

public final class MainActivity extends Activity {
 private final ExecutorService worker=Executors.newSingleThreadExecutor();
 private LocalModel model;
 private SelectionView stage;
 private TextView status,source,caption;
 private LinearLayout candidates;
 private SeekBar seek;
 private Button find,scan;
 private Bitmap frame;
 private RectF region;
 private MediaMetadataRetriever video;
 private long durationMs=0,positionMs=0;
 private volatile boolean busy=false,playing=false;
 private LocalModel.Result selected;
 private int ink=0xff20351e;
 private int dp(float n){return (int)(n*getResources().getDisplayMetrics().density+.5f);}
 private TextView text(String value,int size,int color){TextView t=new TextView(this);t.setText(value);t.setTextSize(size);t.setTextColor(color);t.setPadding(0,dp(5),0,dp(5));return t;}
 private Button button(String value,LinearLayout row,Runnable action){Button b=new Button(this);b.setText(value);b.setTextColor(ink);b.setAllCaps(false);row.addView(b,new LinearLayout.LayoutParams(0,dp(50),1));b.setOnClickListener(v->{if(!busy)action.run();});return b;}
 private LinearLayout row(LinearLayout parent){LinearLayout r=new LinearLayout(this);r.setOrientation(LinearLayout.HORIZONTAL);parent.addView(r,new LinearLayout.LayoutParams(-1,-2));return r;}
 @Override public void onCreate(Bundle saved){
  super.onCreate(saved);getWindow().setStatusBarColor(0xff20351e);getWindow().setNavigationBarColor(0xff20351e);
  ScrollView scroll=new ScrollView(this);LinearLayout layout=new LinearLayout(this);layout.setOrientation(1);layout.setPadding(dp(22),dp(18),dp(22),dp(24));layout.setBackgroundColor(0xfff3f3ed);scroll.addView(layout);setContentView(scroll);
  layout.addView(text("◈  focus  /  LOCAL",30,ink));layout.addView(text("模型在这台平板运行 · 无需电脑或网络",14,0xff657a52));
  source=text("请选择本地输入",14,ink);layout.addView(source);
  stage=new SelectionView(this);int height=(int)Math.min(getResources().getDisplayMetrics().heightPixels*.47,getResources().getDisplayMetrics().widthPixels*.6);layout.addView(stage,new LinearLayout.LayoutParams(-1,Math.max(dp(250),height)));
  stage.listener=r->{region=r;selected=null;stage.setMask(null);candidates.removeAllViews();status.setText("区域已保存，笔迹已清除。点击“寻找物体”，再选择候选。");update();};
  LinearLayout inputs=row(layout);button("内置测试视频",inputs,()->loadBuiltin(false));button("选择视频",inputs,()->pick("video/*",11));button("拍照",inputs,this::camera);button("选择图片",inputs,()->pick("image/*",12));
  seek=new SeekBar(this);seek.setMax(1000);layout.addView(seek);seek.setEnabled(false);seek.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener(){public void onStartTrackingTouch(SeekBar b){}public void onProgressChanged(SeekBar b,int value,boolean user){}public void onStopTrackingTouch(SeekBar b){if(!busy&&video!=null){positionMs=durationMs*b.getProgress()/1000;readVideoFrame(positionMs);}}});
  caption=text("画圈选择区域，再确认要分割的物体。",14,ink);layout.addView(caption);
  LinearLayout actions=row(layout);find=button("寻找物体",actions,this::findObjects);scan=button("实验逐帧分割",actions,this::startScan);Button stop=button("停止 / 重选",actions,()->{});stop.setOnClickListener(v->{playing=false;selected=null;region=null;stage.setMask(null);candidates.removeAllViews();update();});
  candidates=new LinearLayout(this);candidates.setOrientation(LinearLayout.VERTICAL);layout.addView(candidates);
  status=text("正在加载平板本地 EdgeTAM 模型…",15,ink);layout.addView(status);
  layout.addView(text("v0.1 测试版：本地 CPU 分割、拍照和视频逐帧处理。\n逐帧模式使用上一掩膜中心作为下一帧提示，尚未接入完整时序记忆、蒸馏权重或可靠的遮挡恢复。相似物体可能换目标。",12,0xff7e866f));
  update();worker.execute(()->{try{model=new LocalModel(this);runOnUiThread(()->{status.setText("模型已就绪，可断开 USB 使用。");update();});if(getIntent().getBooleanExtra("selftest",false))runOnUiThread(()->loadBuiltin(true));}catch(Throwable e){fail(e);}});
 }
 private void update(){find.setEnabled(model!=null&&frame!=null&&region!=null&&!busy&&!playing);scan.setEnabled(model!=null&&video!=null&&selected!=null&&!busy&&!playing);stage.locked=busy||playing;seek.setEnabled(video!=null&&!busy&&!playing);}
 private void pick(String type,int code){playing=false;Intent intent=new Intent(Intent.ACTION_OPEN_DOCUMENT).setType(type).addCategory(Intent.CATEGORY_OPENABLE);startActivityForResult(intent,code);}
 private void camera(){playing=false;Intent intent=new Intent(MediaStore.ACTION_IMAGE_CAPTURE);if(intent.resolveActivity(getPackageManager())!=null)startActivityForResult(intent,13);else status.setText("未找到相机应用，请选择本地图片测试。");}
 @Override protected void onActivityResult(int request,int result,Intent data){
  super.onActivityResult(request,result,data);if(result!=RESULT_OK||data==null)return;
  if(request==13){Bitmap image=(Bitmap)data.getExtras().get("data");if(image!=null){releaseVideo();showImage(image,"平板相机照片（系统相机预览尺寸）");}}
  else if(request==12){try(InputStream stream=getContentResolver().openInputStream(data.getData())){Bitmap image=BitmapFactory.decodeStream(stream);if(image==null)throw new IOException("无法读取图片");releaseVideo();showImage(shrink(image),"本地图片");}catch(Throwable e){fail(e);}}
  else if(request==11){Uri uri=data.getData();busy=true;update();worker.execute(()->{try{releaseVideo();video=new MediaMetadataRetriever();video.setDataSource(this,uri);durationMs=Long.parseLong(video.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION));Bitmap image=videoFrame(0);runOnUiThread(()->{showImage(image,"本地视频 · "+durationMs/1000+" 秒");busy=false;update();});}catch(Throwable e){fail(e);}});}
 }
 private Bitmap shrink(Bitmap image){float scale=Math.min(1,1280f/Math.max(image.getWidth(),image.getHeight()));return scale<1?Bitmap.createScaledBitmap(image,(int)(image.getWidth()*scale),(int)(image.getHeight()*scale),true):image;}
 private void showImage(Bitmap image,String label){frame=image;region=null;selected=null;positionMs=0;source.setText(label);stage.setImage(image);candidates.removeAllViews();status.setText("请在画面中圈出目标的大致范围。");update();}
 private void releaseVideo(){if(video!=null){video.release();video=null;}}
 private Bitmap videoFrame(long ms)throws IOException{Bitmap image=video.getScaledFrameAtTime(ms*1000,MediaMetadataRetriever.OPTION_CLOSEST,960,540);if(image==null)throw new IOException("无法解码这一帧");return image;}
 private void readVideoFrame(long ms){busy=true;update();worker.execute(()->{try{Bitmap image=videoFrame(ms);runOnUiThread(()->{frame=image;region=null;selected=null;stage.setImage(image);candidates.removeAllViews();busy=false;source.setText("本地视频 · "+ms/1000f+" 秒");status.setText("当前帧已加载，请重新圈选物体。");update();});}catch(Throwable e){fail(e);}});}
 private void loadBuiltin(boolean selftest){busy=true;update();status.setText("正在读取 APK 内置视频…");worker.execute(()->{try{
  File file=new File(getFilesDir(),"test.mp4");if(!file.isFile())try(InputStream input=getAssets().open("test.mp4");OutputStream output=new FileOutputStream(file)){byte[] bytes=new byte[65536];int n;while((n=input.read(bytes))!=-1)output.write(bytes,0,n);}
  releaseVideo();video=new MediaMetadataRetriever();video.setDataSource(file.getAbsolutePath());durationMs=Long.parseLong(video.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION));Bitmap image=videoFrame(0);
  runOnUiThread(()->{showImage(image,"APK 内置 test.mp4 · "+durationMs/1000f+" 秒");busy=false;update();if(selftest){region=new RectF(.18f,.23f,.43f,.76f);findObjects(true);}});
 }catch(Throwable e){fail(e);}});}
 private void findObjects(){findObjects(false);}
 private void findObjects(boolean selftest){if(frame==null||region==null)return;busy=true;update();status.setText("平板本地推理中…");final Bitmap input=frame;final RectF box=new RectF(region);
  worker.execute(()->{try{
   ArrayList<LocalModel.Result> results=new ArrayList<>();float[] positions=box.width()>.4f?new float[]{.25f,.75f,.5f}:new float[]{.5f};
   for(float p:positions){LocalModel.Result result=model.segment(input,box.left+box.width()*p,box.top+box.height()*.25f,box.left+box.width()*p,box.top+box.height()*.75f);boolean duplicate=false;for(LocalModel.Result old:results)duplicate|=LocalModel.duplicate(old,result);if(result.area()>30&&!duplicate)results.add(result);}
   if(selftest){org.json.JSONObject report=new org.json.JSONObject();report.put("device",Build.MODEL);report.put("source","APK bundled test.mp4");report.put("backend",model.backend);report.put("gpu_error",model.gpuError);report.put("candidates",results.size());if(!results.isEmpty()){report.put("mask_pixels",results.get(0).area());report.put("inference_ms",results.get(0).milliseconds);Bitmap preview=preview(input,results.get(0));try(OutputStream out=new FileOutputStream(new File(getFilesDir(),"selftest.png"))){preview.compress(Bitmap.CompressFormat.PNG,100,out);}}try(FileWriter out=new FileWriter(new File(getFilesDir(),"selftest.json"))){out.write(report.toString(2));}Log.i("FocusLocal","SELFTEST "+report);}
   runOnUiThread(()->{candidates.removeAllViews();for(int i=0;i<results.size();i++){final LocalModel.Result mask=results.get(i);Button choice=new Button(this);choice.setAllCaps(false);choice.setText("候选 "+(i+1)+" · "+mask.milliseconds+" ms · 点击确认");candidates.addView(choice);choice.setOnClickListener(v->{selected=mask;stage.setMask(mask);status.setText("已选择此物体 · 平板本地 CPU · "+mask.milliseconds+" ms（单次，非性能结论）");update();});choice.setOnLongClickListener(v->{stage.setMask(mask);return true;});}if(!results.isEmpty()){stage.setMask(results.get(0));status.setText("候选已生成。预览当前候选，点击按钮确认；长按其他候选可切换预览。");}else status.setText("没有可靠掩膜，请圈得更紧或换一张图片。");busy=false;update();});
  }catch(Throwable e){fail(e);}});
 }
 private Bitmap preview(Bitmap image,LocalModel.Result result){Bitmap out=image.copy(Bitmap.Config.ARGB_8888,true);Canvas canvas=new Canvas(out);int[] colors=new int[65536];for(int i=0;i<colors.length;i++)colors[i]=result.mask[i]?0x886CEB8B:0;Bitmap mask=Bitmap.createBitmap(colors,256,256,Bitmap.Config.ARGB_8888);canvas.drawBitmap(mask,null,new Rect(0,0,out.getWidth(),out.getHeight()),new Paint(3));mask.recycle();return out;}
 private void startScan(){if(selected==null||video==null)return;playing=true;busy=true;update();status.setText("实验逐帧分割：不含时序记忆，可随时停止。");final float[] start=selected.center();worker.execute(()->{float x=start[0],y=start[1];try{
  for(long ms=positionMs+500;playing&&ms<durationMs;ms+=500){Bitmap image=videoFrame(ms);LocalModel.Result result=model.segment(image,x,y);if(result.area()>30){float[] center=result.center();x=center[0];y=center[1];}final long time=ms;runOnUiThread(()->{frame=image;stage.setImage(image);stage.setMask(result);seek.setProgress((int)(time*1000/durationMs));source.setText("本地逐帧 · "+time/1000f+" 秒");status.setText(result.area()>30?"实验逐帧提示分割 · "+result.milliseconds+" ms · 不保证同一实例":"目标掩膜丢失，请停止并重新选择");});if(result.area()<=30)break;}
  runOnUiThread(()->{playing=false;busy=false;selected=null;update();});
 }catch(Throwable e){fail(e);}});}
 private void fail(Throwable e){Log.e("FocusLocal","Failure",e);runOnUiThread(()->{playing=false;busy=false;status.setText("操作失败："+e.getClass().getSimpleName()+" · "+e.getMessage());update();});}
 @Override protected void onPause(){super.onPause();playing=false;}
 @Override protected void onDestroy(){playing=false;worker.shutdown();super.onDestroy();}
}
