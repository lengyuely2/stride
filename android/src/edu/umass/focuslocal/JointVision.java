package edu.umass.focuslocal;

import android.graphics.Bitmap;
import org.opencv.android.Utils;
import org.opencv.core.*;
import org.opencv.imgproc.Imgproc;
import java.util.ArrayList;
import java.util.Arrays;

/** Pixel-space helpers from run_tracker.py, including the scale of the look-alike match. */
final class JointVision {
    static {System.loadLibrary("opencv_java4");}
    static Mat rgb(Bitmap image){
        Mat rgba=new Mat(),rgb=new Mat();Utils.bitmapToMat(image,rgba);
        Imgproc.cvtColor(rgba,rgb,Imgproc.COLOR_RGBA2RGB);rgba.release();return rgb;
    }
    static Mat binary(float[] low,int w,int h){
        Mat original=new Mat(256,256,CvType.CV_32F),resized=new Mat(),result=new Mat();
        original.put(0,0,low);Imgproc.resize(original,resized,new Size(w,h));
        Core.compare(resized,new Scalar(0),result,Core.CMP_GT);
        original.release();resized.release();return result;
    }
    static Mat component(Mat binary,double x,double y){
        Mat labels=new Mat(),stats=new Mat(),centers=new Mat(),result=new Mat();
        try{
            int count=Imgproc.connectedComponentsWithStats(binary,labels,stats,centers,8,CvType.CV_32S);
            if(count<=1){binary.copyTo(result);return result;}
            int k=(int)labels.get(Math.min(binary.rows()-1,Math.max(0,(int)y)),Math.min(binary.cols()-1,Math.max(0,(int)x)))[0];
            if(k==0){
                k=1;
                for(int i=2;i<count;i++)if(stats.get(i,Imgproc.CC_STAT_AREA)[0]>stats.get(k,Imgproc.CC_STAT_AREA)[0])k=i;
            }
            Core.compare(labels,new Scalar(k),result,Core.CMP_EQ);return result;
        }finally{labels.release();stats.release();centers.release();}
    }
    static Rect bounds(Mat mask){return Imgproc.boundingRect(mask);}
    static double[] box(Rect r){return r.empty()?null:new double[]{r.x+r.width*.5,r.y+r.height*.5,r.width,r.height};}
    static final class Match {
        final int x,y;final double score,scale;
        Match(int x,int y,double score,double scale){this.x=x;this.y=y;this.score=score;this.scale=scale;}
    }
    private static void block(Mat response,double x,double y,double hw,double hh){
        int x0=Math.max(0,(int)(x-hw)),y0=Math.max(0,(int)(y-hh));
        int x1=Math.min(response.cols(),Math.max(x0+1,(int)(x+hw))),y1=Math.min(response.rows(),Math.max(y0+1,(int)(y+hh)));
        if(x1>x0&&y1>y0){Mat region=response.submat(y0,y1,x0,x1);region.setTo(new Scalar(-1));region.release();}
    }
    static Match find(Mat image,Mat refImage,Rect ref,boolean skipSelf,double[] exclude,double threshold){
        if(ref.width<8||ref.height<8)return null;
        Match best=null;
        Mat tpl=refImage.submat(ref),scaled=new Mat(),response=new Mat();
        try{
            for(double s:new double[]{.8,.9,1,1.1,1.25}){
                Imgproc.resize(tpl,scaled,new Size(),s,s,Imgproc.INTER_LINEAR);
                int w=scaled.cols(),h=scaled.rows();
                if(w>=image.cols()||h>=image.rows())continue;
                Imgproc.matchTemplate(image,scaled,response,Imgproc.TM_CCOEFF_NORMED);
                if(skipSelf)block(response,ref.x+ref.width*.5-w*.5,ref.y+ref.height*.5-h*.5,ref.width*.5,ref.height*.5);
                if(exclude!=null)block(response,exclude[0]-w*.5,exclude[1]-h*.5,.9*(exclude[2]+w)*.5,.9*(exclude[3]+h)*.5);
                Core.MinMaxLocResult m=Core.minMaxLoc(response);
                if(best==null||m.maxVal>best.score)best=new Match((int)(m.maxLoc.x+w*.5),(int)(m.maxLoc.y+h*.5),m.maxVal,s);
            }
            return best!=null&&best.score>=threshold?best:null;
        }finally{tpl.release();scaled.release();response.release();}
    }
    static Mat transfer(Mat ref,Rect bounds,Match match){
        Mat crop=ref.submat(bounds),scaled=new Mat(),out=Mat.zeros(ref.size(),CvType.CV_8U);
        try{
            Imgproc.resize(crop,scaled,new Size(),match.scale,match.scale,Imgproc.INTER_NEAREST);
            int x=(int)(match.x-scaled.cols()*.5),y=(int)(match.y-scaled.rows()*.5);
            int x0=Math.max(x,0),y0=Math.max(y,0),x1=Math.min(out.cols(),x+scaled.cols()),y1=Math.min(out.rows(),y+scaled.rows());
            if(x1>x0&&y1>y0){
                Mat from=scaled.submat(y0-y,y1-y,x0-x,x1-x),to=out.submat(y0,y1,x0,x1);
                from.copyTo(to);from.release();to.release();
            }
            return out;
        }finally{crop.release();scaled.release();}
    }
    static float[] prompts(Mat mask,double[] negative){
        Mat eroded=new Mat(),kernel=Mat.ones(5,5,CvType.CV_8U);
        Imgproc.erode(mask,eroded,kernel);kernel.release();
        if(Core.countNonZero(eroded)==0)mask.copyTo(eroded);
        Rect bounds=bounds(eroded);
        if(bounds.empty()){eroded.release();throw new IllegalStateException("The look-alike mask is empty");}
        Mat roi=eroded.submat(bounds);
        byte[] data=new byte[bounds.width*bounds.height];roi.get(0,0,data);roi.release();eroded.release();
        boolean tall=bounds.height>=bounds.width;
        int[] histogram=new int[tall?bounds.height:bounds.width];
        double cx=0,cy=0;int count=0;
        for(int i=0;i<data.length;i++)if(data[i]!=0){
            int x=i%bounds.width,y=i/bounds.width;cx+=x;cy+=y;count++;histogram[tall?y:x]++;
        }
        cx/=count;cy/=count;float[] out=new float[8];
        for(int k=0;k<3;k++){
            double rank=(.2+.3*k)*(count-1);int lo=(int)rank,hi=(int)Math.ceil(rank),cum=0;
            int a=0,b=0;
            for(int j=0;j<histogram.length;j++){
                if(cum<=lo&&lo<cum+histogram[j])a=j;
                if(cum<=hi&&hi<cum+histogram[j]){b=j;break;}
                cum+=histogram[j];
            }
            double q=a+(rank-lo)*(b-a),tx=tall?cx:q,ty=tall?q:cy,best=Double.POSITIVE_INFINITY;
            int selected=0;
            for(int i=0;i<data.length;i++)if(data[i]!=0){
                double dx=i%bounds.width-tx,dy=i/bounds.width-ty,d=dx*dx+dy*dy;
                if(d<best){best=d;selected=i;}
            }
            out[k*2]=(bounds.x+selected%bounds.width)/(float)mask.cols();
            out[k*2+1]=(bounds.y+selected/bounds.width)/(float)mask.rows();
        }
        out[6]=(float)(negative[0]/mask.cols());out[7]=(float)(negative[1]/mask.rows());return out;
    }
}
