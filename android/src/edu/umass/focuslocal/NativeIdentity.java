package edu.umass.focuslocal;
import android.graphics.Bitmap;
import java.util.*;
import org.opencv.android.Utils;
import org.opencv.core.*;
import org.opencv.features2d.*;
import org.opencv.imgproc.Imgproc;
import org.opencv.calib3d.Calib3d;

/** Immutable masked ORB reference. Geometry alone cannot identify a returning look-alike. */
public final class NativeIdentity implements AutoCloseable {
 private final ORB orb=ORB.create(600,1.2f,6,8,0,2,ORB.HARRIS_SCORE,21,8);
 private final DescriptorMatcher matcher=BFMatcher.create(Core.NORM_HAMMING,false);
 private final Mat descriptors=new Mat();private final MatOfKeyPoint keypoints=new MatOfKeyPoint();
 private final int width,height;private final NativeMotion.Geometry anchor;
 public int matches=0,inliers=0;public boolean verified=false;
 private double lastX,lastY;
 public float[] search(Bitmap frame){boolean[] whole=new boolean[65536];Arrays.fill(whole,true);if(!verify(frame,whole))return null;double d=anchor.width*.18;return new float[]{(float)Math.max(.01,lastX-d),(float)lastY,(float)Math.min(.99,lastX+d),(float)lastY};}
 public NativeIdentity(Bitmap frame,boolean[] mask){width=frame.getWidth();height=frame.getHeight();anchor=NativeMotion.geometry(mask);extract(frame,mask,keypoints,descriptors);}
 private void extract(Bitmap frame,boolean[] mask,MatOfKeyPoint keys,Mat output){
  Mat rgba=new Mat(),gray=new Mat(),small=new Mat(256,256,CvType.CV_8UC1),region=new Mat();byte[] bytes=new byte[65536];for(int i=0;i<bytes.length;i++)bytes[i]=mask[i]?(byte)255:0;small.put(0,0,bytes);
  try{Utils.bitmapToMat(frame,rgba);Imgproc.cvtColor(rgba,gray,Imgproc.COLOR_RGBA2GRAY);Imgproc.resize(small,region,new Size(frame.getWidth(),frame.getHeight()),0,0,Imgproc.INTER_NEAREST);orb.detectAndCompute(gray,region,keys,output);}finally{rgba.release();gray.release();small.release();region.release();}
 }
 public boolean verify(Bitmap frame,boolean[] mask){
  matches=inliers=0;verified=false;if(descriptors.rows()<8)return false;Mat current=new Mat(),homography=null,valid=new Mat();MatOfKeyPoint keys=new MatOfKeyPoint();MatOfPoint2f from=new MatOfPoint2f(),to=new MatOfPoint2f();ArrayList<MatOfDMatch> neighbors=new ArrayList<>();
  try{extract(frame,mask,keys,current);if(current.rows()<8)return false;matcher.knnMatch(descriptors,current,neighbors,2);KeyPoint[] a=keypoints.toArray(),b=keys.toArray();ArrayList<Point> source=new ArrayList<>(),target=new ArrayList<>();HashSet<Integer> used=new HashSet<>();double distance=0;
   for(MatOfDMatch pair:neighbors){DMatch[] match=pair.toArray();if(match.length>=2&&match[0].distance<match[1].distance*.72&&match[0].distance<55&&used.add(match[0].trainIdx)){source.add(a[match[0].queryIdx].pt);target.add(b[match[0].trainIdx].pt);distance+=match[0].distance;}}
   matches=source.size();if(matches<8||distance/matches>42)return false;from.fromList(source);to.fromList(target);homography=Calib3d.findHomography(from,to,Calib3d.RANSAC,3,valid);if(homography.empty())return false;byte[] flags=new byte[(int)valid.total()];valid.get(0,0,flags);double x0=width,y0=height,x1=0,y1=0;for(int i=0;i<flags.length;i++)if(flags[i]!=0){inliers++;Point p=source.get(i);x0=Math.min(x0,p.x);x1=Math.max(x1,p.x);y0=Math.min(y0,p.y);y1=Math.max(y1,p.y);}
   if(inliers<8||inliers<matches*.65||(x1-x0)*(y1-y0)<anchor.width*width*anchor.height*height*.12)return false;
   MatOfPoint2f center=new MatOfPoint2f(new Point(anchor.x*width,anchor.y*height)),projected=new MatOfPoint2f();
   try{Core.perspectiveTransform(center,projected,homography);Point point=projected.toArray()[0];NativeMotion.Geometry g=NativeMotion.geometry(mask);lastX=point.x/frame.getWidth();lastY=point.y/frame.getHeight();verified=Double.isFinite(lastX)&&Double.isFinite(lastY)&&lastX>.01&&lastX<.99&&lastY>.01&&lastY<.99&&Math.hypot(lastX-g.x,lastY-g.y)<Math.hypot(g.width,g.height)*.35;return verified;}finally{center.release();projected.release();}
  }finally{current.release();valid.release();keys.release();from.release();to.release();if(homography!=null)homography.release();for(MatOfDMatch pair:neighbors)pair.release();}
 }
 public void close(){descriptors.release();keypoints.release();orb.clear();matcher.clear();}
}
