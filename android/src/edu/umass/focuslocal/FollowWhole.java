package edu.umass.focuslocal;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import org.json.JSONArray;
import org.json.JSONObject;
import org.opencv.core.*;
import org.opencv.imgproc.Imgproc;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.*;

/** Propagate the selected can's silhouette; its printed mark verifies identity at crossings. */
public final class FollowWhole implements AutoCloseable {
    private static final int W=320,H=180,FPS=30;
    private final Mat gray=new Mat(H,W,CvType.CV_8UC1),colored=new Mat(H,W,CvType.CV_8UC3);
    private final int[] pixels=new int[W*H];
    private final byte[] luminance=new byte[W*H],rgb=new byte[W*H*3];
    private final List<Mat> templates=new ArrayList<>();
    private final Mat scores=new Mat(),initialMask;
    private final Rect seed;
    private final double u,v;
    private final JSONArray neural;
    private int anchor=-1,missing;
    private Fit last;
    private double vx,vy;

    static final class Fit {
        final Rect box;
        final double score;
        Fit(Rect box,double score){this.box=box; this.score=score;}
    }

    void read(Bitmap image) {
        Bitmap small=Bitmap.createScaledBitmap(image,W,H,true);
        small.getPixels(pixels,0,W,0,0,W,H);
        if(small!=image)small.recycle();
        for(int i=0;i<pixels.length;i++) {
            int r=Color.red(pixels[i]),g=Color.green(pixels[i]),b=Color.blue(pixels[i]);
            luminance[i]=(byte)((77*r+150*g+29*b)>>8);
            rgb[3*i]=(byte)r; rgb[3*i+1]=(byte)g; rgb[3*i+2]=(byte)b;
        }
        gray.put(0,0,luminance);colored.put(0,0,rgb);
    }

    private static byte[] previewMask(Bitmap raw,Bitmap marked) {
        Bitmap a=Bitmap.createScaledBitmap(raw,W,H,true),b=Bitmap.createScaledBitmap(marked,W,H,true);
        int[] original=new int[W*H],overlay=new int[W*H];
        a.getPixels(original,0,W,0,0,W,H);b.getPixels(overlay,0,W,0,0,W,H);
        if(a!=raw)a.recycle();if(b!=marked)b.recycle();
        byte[] mask=new byte[W*H];
        for(int i=0;i<mask.length;i++){
            int p=original[i],q=overlay[i];
            if((Color.green(q)-Color.red(q))-(Color.green(p)-Color.red(p))>32) mask[i]=(byte)255;
        }
        return mask;
    }
    FollowWhole(Bitmap first,byte[] mask,double lx,double ly,JSONArray measurements) {
        neural=measurements;read(first);
        int x0=W,y0=H,x1=-1,y1=-1;
        for(int i=0;i<mask.length;i++) if(mask[i]!=0){
            int x=i%W,y=i/W;
            x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);
        }
        seed=new Rect(x0,y0,x1-x0+1,y1-y0+1);
        if(seed.width<10||seed.height<10||!seed.contains(new Point(lx,ly)))
            throw new IllegalArgumentException("Model selection and identity point do not agree.");
        u=(lx-x0)/seed.width;v=(ly-y0)/seed.height;
        Mat fullMask=new Mat(H,W,CvType.CV_8UC1);
        fullMask.put(0,0,mask);
        Mat roi=fullMask.submat(seed);initialMask=roi.clone();roi.release();fullMask.release();
        Mat reference=gray.submat(seed);
        for(double scale=.58;scale<=1.75;scale+=.045) {
            Mat resized=new Mat();
            Imgproc.resize(reference,resized,new Size(Math.round(seed.width*scale),Math.round(seed.height*scale)));
            templates.add(resized);
        }
        reference.release();last=new Fit(seed,1);
    }
    private double labelX(Rect b){return b.x+b.width*u;}
    private double labelY(Rect b){return b.y+b.height*v;}

    private Fit locate(double x,double y,int radius, boolean visible) {
        Fit best=null;
        for(Mat t:templates) {
            int w=t.cols(), h=t.rows();
            int left=(int)Math.round(x-w*u), top=(int)Math.round(y-h*v);
            int x0=Math.max(0,left-radius),y0=Math.max(0,top-radius);
            int x1=Math.min(W,left+w+radius+1),y1=Math.min(H,top+h+radius+1);
            if(x1-x0<w || y1-y0<h)continue;
            Rect area=new Rect(x0,y0,x1-x0,y1-y0);
            Mat scene=gray.submat(area);
            Imgproc.matchTemplate(scene,t,scores,Imgproc.TM_CCOEFF_NORMED);scene.release();
            Core.MinMaxLocResult peak=Core.minMaxLoc(scores);
            Rect found=new Rect(x0+(int)peak.maxLoc.x,y0+(int)peak.maxLoc.y,w,h);
            double score=peak.maxVal-.006*Math.hypot(labelX(found)-x,labelY(found)-y);
            if(!visible)score-=.04*Math.abs(Math.log(w/(double)last.box.width));
            if(best==null||score>best.score)best=new Fit(found,score);
        }
        return best;
    }

    Fit track(double seconds,double lx,double ly,double ex,double ey) throws Exception {
        while(anchor+1<neural.length()&&neural.getJSONObject(anchor+1).getDouble("sourceSeconds")<=seconds)anchor++;
        boolean visible=lx>=0;
        double px=visible?lx:labelX(last.box)+vx*Math.min(3,missing+1);
        double py=visible?ly:labelY(last.box)+vy*Math.min(3,missing+1);
        Fit fit=locate(px,py,visible?7:9,visible);
        if(!visible && anchor>=0 && (fit==null || fit.score<.64)) {
            JSONObject point=neural.getJSONObject(anchor);
            if(point.optBoolean("accepted") && seconds-point.getDouble("sourceSeconds")<.45) {
                double nx=point.getDouble("cx")*W+(u-.5)*last.box.width;
                double ny=point.getDouble("cy")*H+(v-.5)*last.box.height;
                if(Math.hypot(nx-px,ny-py)<24) {
                    Fit auxiliary=locate(nx,ny,5,false);
                    if(auxiliary!=null && (fit==null||auxiliary.score>fit.score))fit=auxiliary;
                }
            }
        }
        boolean excluded=fit!=null && !visible && ex>=0
            && Math.hypot(labelX(fit.box)-ex,labelY(fit.box)-ey)<.34*fit.box.width;
        if(fit==null || excluded || fit.score<(visible?.50:.64)) {missing++;return null;}
        double dx=labelX(fit.box)-labelX(last.box),dy=labelY(fit.box)-labelY(last.box);
        vx=missing>0?0:.5*vx+.5*dx; vy=missing>0?0:.5*vy+.5*dy;
        last=fit;missing=0;return fit;
    }

    /** Refine the transported neural outline against colors in this frame. */
    Bitmap silhouette(Rect box) {
        Rect outer=new Rect(Math.max(0,box.x-4),Math.max(0,box.y-4),0,0);
        outer.width=Math.min(W,box.x+box.width+4)-outer.x;
        outer.height=Math.min(H,box.y+box.height+4)-outer.y;
        Mat prior=new Mat(),roi=colored.submat(outer),mask=Mat.zeros(outer.height,outer.width,CvType.CV_8UC1);
        Mat bg=new Mat(),fg=new Mat();
        try {
            Imgproc.resize(initialMask,prior,new Size(box.width,box.height),0,0,Imgproc.INTER_NEAREST);
            byte[] training=new byte[outer.width*outer.height],warped=new byte[box.width*box.height];
            prior.get(0,0,warped);
            for(int y=0;y<box.height;y++)for(int x=0;x<box.width;x++) {
                int j=(y+box.y-outer.y)*outer.width+x+box.x-outer.x;
                training[j]=(byte)(warped[y*box.width+x]!=0?Imgproc.GC_PR_FGD:Imgproc.GC_PR_BGD);
            }
            mask.put(0,0,training);
            Imgproc.grabCut(roi,mask,new Rect(),bg,fg,1,Imgproc.GC_INIT_WITH_MASK);
            mask.get(0,0,training);
            int[] overlay=new int[box.width*box.height];
            for(int y=0;y<box.height;y++)for(int x=0;x<box.width;x++) {
                int j=(y+box.y-outer.y)*outer.width+x+box.x-outer.x;
                if((training[j]&1)!=0)overlay[y*box.width+x]=0x48ff4038;
            }
            return Bitmap.createBitmap(overlay,box.width,box.height,Bitmap.Config.ARGB_8888);
        } finally {prior.release();roi.release();mask.release();fg.release();bg.release();}
    }

    static void draw(Bitmap output,Rect box,Bitmap silhouette) {
        RectF bounds=new RectF(box.x*output.getWidth()/(float)W,box.y*output.getHeight()/(float)H,
            (box.x+box.width)*output.getWidth()/(float)W,(box.y+box.height)*output.getHeight()/(float)H);
        Canvas canvas=new Canvas(output);
        canvas.drawBitmap(silhouette,null,bounds,new Paint(Paint.FILTER_BITMAP_FLAG));
        Paint border=new Paint(Paint.ANTI_ALIAS_FLAG);
        border.setStyle(Paint.Style.STROKE);border.setStrokeWidth(Math.max(2,output.getWidth()/320f));
        border.setColor(0xffed3933);canvas.drawRoundRect(bounds,3,3,border);
    }
    public void close(){
        for(Mat t:templates)t.release();gray.release();colored.release();scores.release();initialMask.release();
    }

    public static void main(String[] args) throws Exception {
        Locale.setDefault(Locale.US);
        System.load(args[0]+"/libc++_shared.so");System.load(args[0]+"/libopencv_java4.so");
        Core.setNumThreads(2);
        Bitmap raw=BitmapFactory.decodeFile(args[3]),mask=BitmapFactory.decodeFile(args[4]);
        JSONArray neural=new JSONObject(new String(Files.readAllBytes(new File(args[5]).toPath()),StandardCharsets.UTF_8)).getJSONArray("events");
        try(BufferedReader marks=new BufferedReader(new FileReader(args[2]));
            NativeVideo video=new NativeVideo(new File(args[1]),640);
            NativeRecorder recorder=new NativeRecorder(new File(args[6]),FPS);
            PrintWriter trace=new PrintWriter(args[7])) {
            marks.readLine();trace.println("seconds,visible,x,y,width,height,score");
            int count=0; NativeVideo.Frame f;FollowWhole tracker=null;
            while((f=video.next())!=null) {
                String line=marks.readLine();if(line==null)throw new EOFException("Missing label frame");
                String[] row=line.split(",");
                if(Math.abs(Double.parseDouble(row[0])-f.seconds)>.002)throw new IOException("Frame timestamp mismatch");
                double lx=Double.parseDouble(row[2])*W,ly=Double.parseDouble(row[3])*H;
                if(count==0) {
                    video.setSampleRate(FPS);tracker=new FollowWhole(raw,previewMask(raw,mask),lx,ly,neural);
                    raw.recycle();mask.recycle();
                }
                tracker.read(f.bitmap);
                Fit fit=tracker.track(f.seconds,lx,ly,Double.parseDouble(row[5])*W,Double.parseDouble(row[6])*H);
                Bitmap output=f.bitmap;
                if(fit!=null) {
                    Rect b=fit.box;
                    if(!output.isMutable())output=f.bitmap.copy(Bitmap.Config.ARGB_8888,true);
                    Bitmap colored=tracker.silhouette(b);draw(output,b,colored);colored.recycle();
                    trace.printf("%.4f,1,%d,%d,%d,%d,%.4f%n",f.seconds,b.x,b.y,b.width,b.height,fit.score);
                }else trace.printf("%.4f,0,-1,-1,-1,-1,0%n",f.seconds);
                recorder.add(output,f.seconds);if(output!=f.bitmap)output.recycle();f.bitmap.recycle();
                if(++count%450==0)System.out.println("whole "+count+" frames at "+f.seconds+" s");
            }
            if(marks.readLine()!=null)throw new IOException("Unexpected extra label frames");
            System.out.println("complete "+count);
        }
    }
}
