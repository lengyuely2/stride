package edu.umass.focuslocal;

import android.graphics.Bitmap;
import org.json.JSONArray;
import org.json.JSONObject;
import org.opencv.core.*;
import org.opencv.imgproc.Imgproc;

/** One-frame-at-a-time version of the logo association and whole silhouette renderers. */
final class WholeObjectTracker implements AutoCloseable {
    static {System.loadLibrary("opencv_java4");Core.setNumThreads(2);}
    private static final int W=320,H=180;
    private final FollowLabel.Matcher mark=new FollowLabel.Matcher();
    private final FollowLabel.Association association=new FollowLabel.Association(new JSONArray());
    private final JSONArray measurements=new JSONArray();
    private FollowWhole whole;
    private FollowWhole.Fit fit;
    private Bitmap silhouette;
    private double lastCheck;
    private int modelCalls;
    private long lastModelMs;

    WholeObjectTracker(Bitmap first,boolean[] selection,LocalModel model,double time) throws Exception {
        try {
            byte[] mask=new byte[W*H];
            int x0=W,y0=H,x1=-1,y1=-1;
            for(int y=0;y<H;y++)for(int x=0;x<W;x++) {
                if(!selection[(int)((y+.5)*256/H)*256+(int)((x+.5)*256/W)])continue;
                mask[y*W+x]=(byte)255;x0=Math.min(x0,x);y0=Math.min(y0,y);x1=Math.max(x1,x);y1=Math.max(y1,y);
            }
            if(x1-x0<10||y1-y0<10)throw new IllegalArgumentException("Select a larger object.");
            mark.read(first);
            Point center=chooseLandmark(mask,x0,y0,x1,y1);
            int hw=Math.max(4,Math.min(18,Math.round((x1-x0+1)*.17f)));
            int hh=Math.max(3,Math.min(14,Math.round((y1-y0+1)*.095f)));
            int x=(int)center.x,y=(int)center.y;
            if(mark.colorCue){
                LocalModel.Result refined=model.segment(first,Math.max(0,x-hw*.72f)/W,Math.max(0,y-hh*.78f)/H,
                        Math.min(W-1,x+hw*.72f)/W,Math.min(H-1,y+hh*.78f)/H,"",true);
                modelCalls++;lastModelMs=refined.milliseconds;
                float[] c=refined.center();int rx=Math.round(c[0]*W),ry=Math.round(c[1]*H);
                if(refined.area()>10 && Math.abs(rx-x)<=hw/2 && Math.abs(ry-y)<=hh/2
                    && rx>=0&&rx<W&&ry>=0&&ry<H&&mask[ry*W+rx]!=0){x=rx;y=ry;}
            }
            x=Math.max(hw,Math.min(W-hw-1,x));y=Math.max(hh,Math.min(H-hh-1,y));
            mark.initialize(x,y,hw,hh);
            association.target.reset(new FollowLabel.Hit(x,y,1,1));
            whole=new FollowWhole(first,mask,x,y,measurements);
            lastCheck=time;
        }catch(Exception e){close();throw e;}
    }
    private static int quantile(int[] histogram,int size,double p){
        int remaining=(int)(p*(size-1));
        for(int i=0;i<histogram.length;i++){remaining-=histogram[i];if(remaining<0)return i-255;}
        return 255;
    }
    private Point chooseLandmark(byte[] mask,int x0,int y0,int x1,int y1) {
        int[] channels={0,8,16};
        int best=-1,cut=0;
        for(int high:channels)for(int low:channels)if(high!=low){
            int[] histogram=new int[511];int count=0;
            for(int i=0;i<mask.length;i++)if(mask[i]!=0){
                int pixel=mark.pixels[i];histogram[255+((pixel>>high)&255)-((pixel>>low)&255)]++;count++;
            }
            int strength=quantile(histogram,count,.99)-quantile(histogram,count,.50);
            if(strength>best){best=strength;cut=quantile(histogram,count,.96);mark.highChannel=high;mark.lowChannel=low;}
        }
        byte[] hot=new byte[mask.length];
        for(int i=0;i<mask.length;i++)if(mask[i]!=0 && mark.chroma(mark.pixels[i])>Math.max(22,cut))hot[i]=(byte)255;
        Mat binary=new Mat(H,W,CvType.CV_8UC1),labels=new Mat(),stats=new Mat(),centers=new Mat();
        Mat kernel=Imgproc.getStructuringElement(Imgproc.MORPH_RECT,new Size(3,3));
        try {
            binary.put(0,0,hot);Imgproc.morphologyEx(binary,binary,Imgproc.MORPH_CLOSE,kernel);
            int parts=Imgproc.connectedComponentsWithStats(binary,labels,stats,centers),area=0;
            Point favorite=null;
            for(int i=1;i<parts;i++){
                int size=(int)stats.get(i,Imgproc.CC_STAT_AREA)[0];
                int cx=(int)Math.round(centers.get(i,0)[0]),cy=(int)Math.round(centers.get(i,1)[0]);
                if(size>area && mask[cy*W+cx]!=0){area=size;favorite=new Point(cx,cy);}
            }
            mark.colorCue=best>35&&area>=12;
            if(mark.colorCue)return favorite;
            // On a neutral-colored target, anchor on interior texture instead of hue.
            double highest=-1;Point center=new Point((x0+x1)/2,(y0+y1)/2);
            for(int y=Math.max(2,y0+2);y<=Math.min(H-3,y1-2);y++)
                for(int x=Math.max(2,x0+2);x<=Math.min(W-3,x1-2);x++){
                    int p=y*W+x;if(mask[p]==0)continue;
                    int dx=(mark.luminance[p+2]&255)-(mark.luminance[p-2]&255);
                    int dy=(mark.luminance[p+2*W]&255)-(mark.luminance[p-2*W]&255);
                    double score=Math.abs(dx*dy);
                    if(score>highest){highest=score;center=new Point(x,y);}
                }
            return center;
        }finally{binary.release();labels.release();stats.release();centers.release();kernel.release();}
    }
    void update(Bitmap image,double time,LocalModel model,boolean live)throws Exception {
        mark.read(image);
        FollowLabel.Hit observed=association.assign(mark.find(),time);
        FollowLabel.Track blocker=association.blocker;
        double ex=blocker.last!=null&&blocker.missing==0?blocker.last.x:-1;
        double ey=ex<0?-1:blocker.last.y;
        // Sparse whole-object memory supports recovery. A look-alike can never force
        // a hand-off through this path: FollowWhole applies its exclusion after fitting.
        // Camera frames arrive in real time. Keep the display responsive while the
        // target is visible and consult the model when appearance tracking loses it.
        if(time-lastCheck>=3 && (!live || (observed==null && fit==null))){
            LocalModel.Result result=model.segment(image,0,0,0,0,"next");
            modelCalls++;lastModelMs=result.milliseconds;lastCheck=time;
            float[] c=result.center();
            boolean usable=result.memoryToken>0 && result.score>=.5 && result.area()>=30;
            measurements.put(new JSONObject().put("sourceSeconds",time).put("accepted",usable).put("cx",c[0]).put("cy",c[1]));
            if(usable && observed!=null && fit!=null && fit.box.contains(new Point(c[0]*W,c[1]*H))
                && (ex<0||!fit.box.contains(new Point(ex,ey))))model.acceptMemory(result.memoryToken);
        }
        whole.read(image);
        fit=whole.track(time,observed==null?-1:observed.x,observed==null?-1:observed.y,ex,ey);
        if(silhouette!=null){silhouette.recycle();silhouette=null;}
        if(fit!=null)silhouette=whole.silhouette(fit.box);
    }
    boolean visible(){return fit!=null;}
    int modelCalls(){return modelCalls;}
    long modelMs(){return lastModelMs;}
    Bitmap render(Bitmap image){
        Bitmap output=image.copy(Bitmap.Config.ARGB_8888,true);
        if(fit!=null)FollowWhole.draw(output,fit.box,silhouette);
        return output;
    }
    JSONObject event(double seconds,int frame)throws Exception {
        JSONObject e=new JSONObject().put("sourceSeconds",seconds).put("sourceFrame",frame).put("visible",visible());
        FollowLabel.Track b=association.blocker;
        if(b.last!=null&&b.missing==0)e.put("excluded",new JSONArray().put(b.last.x/W).put(b.last.y/H));
        if(fit!=null){Rect r=fit.box;e.put("box",new JSONArray().put(r.x/(double)W).put(r.y/(double)H)
                .put((r.x+r.width)/(double)W).put((r.y+r.height)/(double)H));}
        return e;
    }
    public void close(){if(silhouette!=null)silhouette.recycle();if(whole!=null)whole.close();mark.close();}
}
