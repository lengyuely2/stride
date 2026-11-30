package edu.umass.focuslocal;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import org.json.JSONArray;
import org.json.JSONObject;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;
import java.io.File;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** Single selected label; the second matching region is used only as an invisible exclusion. */
public final class FollowLabel {
    private static final int W = 320, H = 180, FPS = 30;
    private static final double INF = 1e5;

    static final class Hit {
        double x, y, scale, quality;
        Hit(double x, double y, double scale, double quality) {
            this.x=x; this.y=y; this.scale=scale; this.quality=quality;
        }
    }

    static final class Track {
        Hit last;
        double vx, vy;
        int missing;
        double px() { return last.x + vx * Math.min(missing + 1, 3); }
        double py() { return last.y + vy * Math.min(missing + 1, 3); }
        double distance(Hit h) { return Math.hypot(px()-h.x, py()-h.y); }
        double cost(Hit h) {
            if (last == null) return INF;
            double distance=distance(h);
            double radius=missing==0 ? 22 : Math.min(70, 26+missing*2);
            if (distance>radius) return INF;
            return distance + 9*Math.abs(Math.log(h.scale/last.scale))
                   + 10*(1-h.quality) + Math.min(7, missing*.8);
        }
        void update(Hit hit) {
            if (hit==null) { missing++; return; }
            if (last!=null && missing<3) {
                vx=.35*vx+.65*(hit.x-last.x)/(missing+1);
                vy=.35*vy+.65*(hit.y-last.y)/(missing+1);
            } else { vx=0; vy=0; }
            last=hit; missing=0;
        }
        void reset(Hit hit) { last=hit; missing=0; vx=0; vy=0; }
    }

    static final class Matcher implements AutoCloseable {
        final int[] pixels=new int[W*H];
        final byte[] luminance=new byte[W*H];
        final Mat gray=new Mat(H,W,CvType.CV_8UC1), scores=new Mat();
        final List<Mat> templates=new ArrayList<>();
        final double[] scales={.65,.8,.90,1,1.17,1.45};
        final double[] referenceLight=new double[16*12],referenceColor=new double[16*12];
        final double[] sampleLight=new double[16*12],sampleColor=new double[16*12];
        int halfWidth, halfHeight;
        int highChannel=0,lowChannel=16;
        boolean colorCue=true;
        int chroma(int pixel){return ((pixel>>highChannel)&255)-((pixel>>lowChannel)&255);}
        void read(Bitmap original) {
            Bitmap working=Bitmap.createScaledBitmap(original,W,H,true);
            working.getPixels(pixels,0,W,0,0,W,H);
            if(working!=original) working.recycle();
            for(int i=0;i<pixels.length;i++) {
                int c=pixels[i];
                luminance[i]=(byte)((77*Color.red(c)+150*Color.green(c)+29*Color.blue(c))>>8);
            }
            gray.put(0,0,luminance);
        }
        void initialize(int x,int y,int hw,int hh) {
            halfWidth=hw; halfHeight=hh;
            sampleContext(x,y,1,referenceLight,referenceColor);
            Mat crop=gray.submat(new Rect(x-hw,y-hh,2*hw+1,2*hh+1));
            for(double scale:scales) {
                Mat scaled=new Mat();
                Imgproc.resize(crop,scaled,new Size(),scale,scale,Imgproc.INTER_LINEAR);
                templates.add(scaled);
            }
            crop.release();
        }
        // The surrounding print and the color contrast of the badge distinguish it
        // from tabletop reflections and the printed objects used to hide the can.
        void sampleContext(int x,int y,double scale,double[] light,double[] color) {
            for(int j=0;j<12;j++)for(int i=0;i<16;i++) {
                int xx=Math.max(0,Math.min(W-1,x+(int)Math.round((-1.1+3.1*i/15.)*halfWidth*scale)));
                int yy=Math.max(0,Math.min(H-1,y+(int)Math.round((-1.5+3.5*j/11.)*halfHeight*scale)));
                int index=yy*W+xx,c=pixels[index];
                light[j*16+i]=luminance[index]&255;
                color[j*16+i]=chroma(c);
            }
        }
        double correlation(double[] reference,double[] sample) {
            double a=0,b=0,aa=0,bb=0,ab=0;
            for(int i=0;i<sample.length;i++) {
                double x=reference[i],y=sample[i];
                a+=x;b+=y;aa+=x*x;bb+=y*y;ab+=x*y;
            }
            int n=sample.length;
            return (n*ab-a*b)/Math.sqrt(Math.max(1,(n*aa-a*a)*(n*bb-b*b)));
        }
        boolean contextMatches(int x,int y,double scale) {
            sampleContext(x,y,scale,sampleLight,sampleColor);
            double light=correlation(referenceLight,sampleLight),color=correlation(referenceColor,sampleColor);
            return colorCue ? light>.36 && color>.43 && light+color>1.08 : light>.66;
        }
        double patchContrast(int x,int y) {
            int sum=0;
            for(int j=-2;j<=2;j++) for(int i=-3;i<=3;i++) {
                int c=pixels[(y+j)*W+x+i];
                sum+=chroma(c);
            }
            return sum/35.;
        }
        List<Hit> find() {
            List<Hit> raw=new ArrayList<>();
            for(int t=0;t<templates.size();t++) {
                Mat template=templates.get(t);
                Imgproc.matchTemplate(gray,template,scores,Imgproc.TM_CCOEFF_NORMED);
                for(int n=0;n<5;n++) {
                    Core.MinMaxLocResult peak=Core.minMaxLoc(scores);
                    if(peak.maxVal<.74) break;
                    int left=(int)peak.maxLoc.x, top=(int)peak.maxLoc.y;
                    int x=left+template.cols()/2,y=top+template.rows()/2;
                    if((!colorCue || patchContrast(x,y)>21) && contextMatches(x,y,scales[t]))
                        raw.add(new Hit(x,y,scales[t],peak.maxVal));
                    Imgproc.rectangle(scores,new Point(left-8,top-6),
                                      new Point(left+8,top+6),new Scalar(-1),-1);
                }
            }
            raw.sort((a,b)->Double.compare(b.quality,a.quality));
            List<Hit> hits=new ArrayList<>();
            for(Hit h:raw) {
                boolean repeat=false;
                for(Hit other:hits) if(Math.hypot(h.x-other.x,h.y-other.y)<9) repeat=true;
                if(!repeat) hits.add(h);
            }
            return hits;
        }
        public void close() {
            for(Mat t:templates)t.release();
            gray.release(); scores.release();
        }
    }

    static final class Association {
        final Track target=new Track(), blocker=new Track();
        final JSONArray neural;
        int anchorIndex=-1;
        Association(JSONArray neural) { this.neural=neural; }
        Hit assign(List<Hit> hits, double seconds) throws Exception {
            while(anchorIndex+1<neural.length()
                    && neural.getJSONObject(anchorIndex+1).getDouble("sourceSeconds")<=seconds)
                anchorIndex++;
            JSONObject anchor=anchorIndex>=0 ? neural.getJSONObject(anchorIndex) : null;
            boolean fresh=anchor!=null && anchor.optBoolean("accepted")
                    && seconds-anchor.getDouble("sourceSeconds")<.55;
            double ax=fresh?anchor.getDouble("cx")*W:0;
            double ay=fresh?anchor.getDouble("cy")*H:0;
            // Predict the competing label first. At an overlap a stationary, already-visible
            // logo must not become the selected one just because the model points there.
            Hit protectedHit=null;
            double otherCost=INF;
            for(Hit h:hits) {
                double c=blocker.cost(h);
                if(c<otherCost) {otherCost=c; protectedHit=h;}
            }
            // An edit or camera jump can move both labels beyond their normal motion gates.
            // Restore their identities only when two distinct patches support the same shift.
            if(protectedHit==null && target.missing==0 && blocker.last!=null && blocker.missing==0) {
                Hit newTarget=null,newOther=null; double error=INF;
                for(Hit a:hits) for(Hit b:hits) {
                    if(a==b || Math.min(a.quality,b.quality)<.82) continue;
                    double axShift=a.x-target.last.x, ayShift=a.y-target.last.y;
                    double bxShift=b.x-blocker.last.x, byShift=b.y-blocker.last.y;
                    double da=Math.hypot(axShift,ayShift), db=Math.hypot(bxShift,byShift);
                    if(Math.min(da,db)<20 || Math.max(da,db)>W*.24)continue;
                    double mismatch=Math.hypot(axShift-bxShift,ayShift-byShift);
                    if(mismatch<=Math.max(6,.40*Math.max(da,db)) && mismatch<error) {
                        newTarget=a; newOther=b; error=mismatch;
                    }
                }
                if(newTarget!=null) {
                    target.reset(newTarget); blocker.reset(newOther); return newTarget;
                }
            }
            Hit chosen=null;
            double best=INF;
            for(Hit h:hits) {
                double tc=target.cost(h);
                if(tc>=INF)continue;
                if(protectedHit!=null && h==protectedHit && blocker.missing<8
                      && blocker.distance(h) < 16*h.scale + 4
                      && (target.missing>1 || otherCost<=tc+1.5))continue;
                // A recent model measurement is supporting evidence, never an override of the veto.
                double score=tc+(fresh?.10*Math.min(35,Math.hypot(h.x-ax,h.y-ay)):0);
                if(score<best){best=score; chosen=h;}
            }
            target.update(chosen);
            Hit other=null;
            if(protectedHit!=null && protectedHit!=chosen)other=protectedHit;
            else if(blocker.last==null || blocker.missing>5) {
                for(Hit h:hits) {
                    if(h==chosen || h.quality<.80)continue;
                    if(Math.hypot(h.x-target.px(), h.y-target.py())<16)continue;
                    if(other==null || h.quality>other.quality)other=h;
                }
            }
            blocker.update(other);
            return chosen;
        }
    }

    public static void main(String[] args) throws Exception {
        Locale.setDefault(Locale.US);
        System.load(args[0]+"/libc++_shared.so");
        System.load(args[0]+"/libopencv_java4.so");
        JSONArray neural=new JSONObject(new String(Files.readAllBytes(new File(args[2]).toPath()),
                                        StandardCharsets.UTF_8)).getJSONArray("events");
        JSONObject seed=neural.getJSONObject(0);
        Association tracking=new Association(neural);
        Paint stroke=new Paint(Paint.ANTI_ALIAS_FLAG);
        stroke.setStyle(Paint.Style.STROKE);
        stroke.setStrokeWidth(3);
        stroke.setColor(Color.rgb(245,44,46));
        try(NativeVideo video=new NativeVideo(new File(args[1]),640);
            NativeRecorder recorder=new NativeRecorder(new File(args[3]),FPS);
            PrintWriter trace=new PrintWriter(args[4]);
            Matcher matcher=new Matcher()) {
            int frame=0;
            NativeVideo.Frame f;
            trace.println("seconds,visible,x,y,score,excluded_x,excluded_y");
            while((f=video.next())!=null) {
                matcher.read(f.bitmap);
                if(frame==0) {
                    video.setSampleRate(FPS);
                    int x=(int)Math.round(seed.getDouble("cx")*W),y=(int)Math.round(seed.getDouble("cy")*H);
                    matcher.initialize(x,y,Integer.parseInt(args[5]),Integer.parseInt(args[6]));
                    tracking.target.update(new Hit(x,y,1,1));
                }
                Hit h=tracking.assign(matcher.find(),f.seconds);
                Bitmap output=f.bitmap;
                if(h!=null) {
                    if(!output.isMutable())output=f.bitmap.copy(Bitmap.Config.ARGB_8888,true);
                    float x=(float)h.x*f.bitmap.getWidth()/W, y=(float)h.y*f.bitmap.getHeight()/H;
                    float rx=(float)(matcher.halfWidth*h.scale*1.68),ry=(float)(matcher.halfHeight*h.scale*1.70);
                    new Canvas(output).drawOval(x-rx,y-ry,x+rx,y+ry,stroke);
                }
                Hit b=tracking.blocker.last;
                trace.printf("%.4f,%d,%.4f,%.4f,%.4f,%.4f,%.4f%n",f.seconds,h==null?0:1,
                    h==null?-1:h.x/W,h==null?-1:h.y/H,h==null?0:h.quality,
                    b==null||tracking.blocker.missing>0?-1:b.x/W,b==null||tracking.blocker.missing>0?-1:b.y/H);
                recorder.add(output,f.seconds);
                if(output!=f.bitmap)output.recycle();
                f.bitmap.recycle();
                if(++frame%300==0)System.out.println("processed "+frame+" frames, "+f.seconds+" s");
            }
            System.out.println("complete "+frame);
        }
    }
}
