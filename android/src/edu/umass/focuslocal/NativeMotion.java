package edu.umass.focuslocal;

import android.graphics.Bitmap;
import java.util.*;
import org.opencv.android.Utils;
import org.opencv.core.*;
import org.opencv.imgproc.Imgproc;
import org.opencv.video.Video;

/** All optical flow and target geometry execute in the APK, never in JavaScript. */
public final class NativeMotion implements AutoCloseable {
 static { System.loadLibrary("opencv_java4");Core.setNumThreads(2); }
 private Mat previous,mask;
 private MatOfPoint2f points=new MatOfPoint2f();
 public double dx=0,dy=0,quality=1;
 public boolean lost=false;
 public String method="native optical flow";
 public final Geometry reference;
 public static final class Geometry {
  public double x,y,area,width,height;
 }
 public static Geometry geometry(boolean[] data){
  Geometry g=new Geometry();int x0=256,y0=256,x1=0,y1=0;
  for(int i=0;i<data.length;i++)if(data[i]){int x=i%256,y=i/256;g.x+=x;g.y+=y;g.area++;x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);}
  if(g.area>0){g.x=g.x/g.area/256;g.y=g.y/g.area/256;g.width=(x1-x0+1)/256.;g.height=(y1-y0+1)/256.;}return g;
 }
 private static Mat gray(Bitmap bitmap){
  Mat rgba=new Mat(),small=new Mat(),out=new Mat();
  try{Utils.bitmapToMat(bitmap,rgba);Imgproc.resize(rgba,small,new Size(320,180));Imgproc.cvtColor(small,out,Imgproc.COLOR_RGBA2GRAY);return out;}finally{rgba.release();small.release();}
 }
 public NativeMotion(Bitmap bitmap,boolean[] initial){
  reference=geometry(initial);previous=gray(bitmap);Mat original=new Mat(256,256,CvType.CV_8UC1);byte[] data=new byte[65536];for(int i=0;i<data.length;i++)data[i]=initial[i]?(byte)255:0;original.put(0,0,data);mask=new Mat();Imgproc.resize(original,mask,new Size(320,180),0,0,Imgproc.INTER_NEAREST);original.release();reseed();
 }
 private Mat projected(){
  Mat out=new Mat(),transform=new Mat(2,3,CvType.CV_64FC1);transform.put(0,0,1,0,dx,0,1,dy);Imgproc.warpAffine(mask,out,transform,new Size(320,180),Imgproc.INTER_NEAREST,Core.BORDER_CONSTANT,new Scalar(0));transform.release();return out;
 }
 private void reseed(){
  Mat region=projected(),work=new Mat(),kernel=Mat.ones(3,3,CvType.CV_8UC1);MatOfPoint corners=new MatOfPoint();
  try{Imgproc.erode(region,work,kernel);Imgproc.goodFeaturesToTrack(previous,corners,100,.008,3,work);if(corners.rows()<12){Imgproc.dilate(region,work,kernel);Imgproc.goodFeaturesToTrack(previous,corners,100,.003,2,work);}points.release();points=new MatOfPoint2f(corners.toArray());}finally{region.release();work.release();kernel.release();corners.release();}
 }
 public boolean update(Bitmap bitmap){
  if(lost)return false;Mat next=gray(bitmap);MatOfPoint2f forward=new MatOfPoint2f(),back=new MatOfPoint2f();MatOfByte status=new MatOfByte(),backStatus=new MatOfByte();MatOfFloat error=new MatOfFloat(),backError=new MatOfFloat();boolean ok=false;
  try{
   if(points.rows()>=6){
    TermCriteria term=new TermCriteria(TermCriteria.COUNT|TermCriteria.EPS,25,.01);
    Video.calcOpticalFlowPyrLK(previous,next,points,forward,status,error,new Size(21,21),3,term);
    Video.calcOpticalFlowPyrLK(next,previous,forward,back,backStatus,backError,new Size(21,21),3,term);
    Point[] a=points.toArray(),b=forward.toArray(),c=back.toArray();byte[] valid=status.toArray(),reverse=backStatus.toArray();float[] errors=error.toArray();ArrayList<Double> xs=new ArrayList<>(),ys=new ArrayList<>();ArrayList<Point> good=new ArrayList<>();
    for(int i=0;i<a.length;i++)if(valid[i]!=0&&reverse[i]!=0&&errors[i]<35&&Math.hypot(c[i].x-a[i].x,c[i].y-a[i].y)<1.25&&b[i].x>0&&b[i].x<319&&b[i].y>0&&b[i].y<179){xs.add(b[i].x-a[i].x);ys.add(b[i].y-a[i].y);good.add(b[i]);}
    if(xs.size()>=6){ArrayList<Double> sortedX=new ArrayList<>(xs),sortedY=new ArrayList<>(ys);Collections.sort(sortedX);Collections.sort(sortedY);double mx=sortedX.get(xs.size()/2),my=sortedY.get(ys.size()/2),sx=0,sy=0;ArrayList<Point> inliers=new ArrayList<>();
     for(int i=0;i<xs.size();i++)if(Math.hypot(xs.get(i)-mx,ys.get(i)-my)<2.5){sx+=xs.get(i);sy+=ys.get(i);inliers.add(good.get(i));}
     if(inliers.size()>=6&&inliers.size()>=xs.size()*.6){dx+=sx/inliers.size();dy+=sy/inliers.size();quality=inliers.size()/(double)a.length;points.release();points=new MatOfPoint2f(inliers.toArray(new Point[0]));method="native optical flow";ok=true;}
    }
   }
   if(!ok)ok=appearance(next);
   if(ok){previous.release();previous=next.clone();if(points.rows()<12||method.equals("native appearance"))reseed();}
   else lost=true;
   return ok;
  }finally{next.release();forward.release();back.release();status.release();backStatus.release();error.release();backError.release();}
 }
 private boolean appearance(Mat next){
  Mat region=projected();MatOfPoint nonzero=new MatOfPoint();Core.findNonZero(region,nonzero);region.release();
  if(nonzero.empty()){nonzero.release();return false;}Rect box=Imgproc.boundingRect(nonzero);nonzero.release();if(box.width<5||box.height<5)return false;
  int x=Math.max(0,box.x-2),y=Math.max(0,box.y-2),w=Math.min(320-x,box.width+4),h=Math.min(180-y,box.height+4),sx=Math.max(0,x-24),sy=Math.max(0,y-24),ex=Math.min(320,x+w+24),ey=Math.min(180,y+h+24);
  Mat template=previous.submat(new Rect(x,y,w,h)),search=next.submat(new Rect(sx,sy,ex-sx,ey-sy)),scores=new Mat();MatOfDouble mean=new MatOfDouble(),std=new MatOfDouble();
  try{Core.meanStdDev(template,mean,std);if(std.toArray()[0]<2)return false;Imgproc.matchTemplate(search,template,scores,Imgproc.TM_CCOEFF_NORMED);Core.MinMaxLocResult peak=Core.minMaxLoc(scores);float[] values=new float[(int)scores.total()];scores.get(0,0,values);double second=-1,exclusion=Math.max(4,Math.min(w,h)*.18);
   for(int i=0;i<values.length;i++)if(Math.hypot(i%scores.cols()-peak.maxLoc.x,i/scores.cols()-peak.maxLoc.y)>exclusion)second=Math.max(second,values[i]);
   if(!Double.isFinite(peak.maxVal)||peak.maxVal<.9||peak.maxVal-second<.02)return false;dx+=sx+peak.maxLoc.x-x;dy+=sy+peak.maxLoc.y-y;quality=peak.maxVal;method="native appearance";return true;
  }finally{template.release();search.release();scores.release();mean.release();std.release();}
 }
 public double overlap(boolean[] candidate){
  Mat reference=projected();byte[] bytes=new byte[320*180];reference.get(0,0,bytes);reference.release();int both=0,either=0;
  for(int y=0;y<180;y++)for(int x=0;x<320;x++){boolean a=bytes[y*320+x]!=0,b=candidate[Math.min(255,y*256/180)*256+Math.min(255,x*256/320)];if(a&&b)both++;if(a||b)either++;}return either>0?both/(double)either:0;
 }
 public void close(){previous.release();mask.release();points.release();}
}
