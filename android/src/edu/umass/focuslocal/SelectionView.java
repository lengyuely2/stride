package edu.umass.focuslocal;

import android.content.Context;
import android.graphics.*;
import android.view.*;

public final class SelectionView extends View {
 public interface Listener{void selected(RectF region);}
 public Listener listener;
 private Bitmap image,overlay;
 private final Paint paint=new Paint(3);
 private final RectF area=new RectF();
 private final Path path=new Path();
 private boolean drawing=false;
 private float x0,y0,x1,y1;
 public boolean locked=false;
 public SelectionView(Context context){super(context);setBackgroundColor(Color.rgb(22,33,24));}
 public void setImage(Bitmap value){image=value;setMask(null);invalidate();}
 public void setMask(LocalModel.Result result){
  if(overlay!=null){overlay.recycle();overlay=null;}
  if(result!=null){int[] colors=new int[65536];for(int i=0;i<colors.length;i++)colors[i]=result.mask[i]?0x776CEB8B:0;overlay=Bitmap.createBitmap(colors,256,256,Bitmap.Config.ARGB_8888);}
  invalidate();
 }
 @Override protected void onDraw(Canvas canvas){
  super.onDraw(canvas);if(image==null){paint.setColor(0xffb8c8ae);paint.setTextSize(18*getResources().getDisplayMetrics().scaledDensity);canvas.drawText("Choose a video or take a photo",20,70,paint);return;}
  float scale=Math.min(getWidth()/(float)image.getWidth(),getHeight()/(float)image.getHeight());float w=image.getWidth()*scale,h=image.getHeight()*scale;
  area.set((getWidth()-w)/2,(getHeight()-h)/2,(getWidth()+w)/2,(getHeight()+h)/2);
  paint.setStyle(Paint.Style.FILL);canvas.drawBitmap(image,null,area,paint);if(overlay!=null)canvas.drawBitmap(overlay,null,area,paint);
  if(drawing){paint.setColor(0xffd5f681);paint.setStrokeWidth(4*getResources().getDisplayMetrics().density);paint.setStyle(Paint.Style.STROKE);canvas.drawPath(path,paint);paint.setStyle(Paint.Style.FILL);}
 }
 private float nx(float x){return Math.max(0,Math.min(1,(x-area.left)/area.width()));}
 private float ny(float y){return Math.max(0,Math.min(1,(y-area.top)/area.height()));}
 @Override public boolean onTouchEvent(MotionEvent event){
  if(image==null||locked||area.width()<=0)return false;
  float x=event.getX(),y=event.getY();
  if(event.getAction()==MotionEvent.ACTION_DOWN){if(!area.contains(x,y))return false;drawing=true;x0=x1=nx(x);y0=y1=ny(y);path.reset();path.moveTo(x,y);getParent().requestDisallowInterceptTouchEvent(true);}
  else if(event.getAction()==MotionEvent.ACTION_MOVE&&drawing){path.lineTo(x,y);x0=Math.min(x0,nx(x));x1=Math.max(x1,nx(x));y0=Math.min(y0,ny(y));y1=Math.max(y1,ny(y));}
  else if(event.getAction()==MotionEvent.ACTION_UP&&drawing){drawing=false;path.reset();getParent().requestDisallowInterceptTouchEvent(false);if(x1-x0>.015&&y1-y0>.015&&listener!=null)listener.selected(new RectF(x0,y0,x1,y1));performClick();}
  else if(event.getAction()==MotionEvent.ACTION_CANCEL){drawing=false;path.reset();}
  invalidate();return true;
 }
 @Override public boolean performClick(){super.performClick();return true;}
}
