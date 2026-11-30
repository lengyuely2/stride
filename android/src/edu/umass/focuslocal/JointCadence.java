package edu.umass.focuslocal;

import android.graphics.Bitmap;
import org.opencv.android.Utils;
import org.opencv.core.Mat;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;
import java.util.Arrays;

/** Reuse the last neural masks briefly when all image regions remain still. */
final class JointCadence {
    private static final int W=192,H=108,TILE=12;
    private final byte[] previous=new byte[W*H], current=new byte[W*H];
    private final int[] changed=new int[(W/TILE)*(H/TILE)];
    private double lastInference=-1, followMotionUntil=0;
    boolean needsInference(Bitmap frame,double seconds) {
        Mat rgba=new Mat(),small=new Mat(),gray=new Mat();
        try {
            Utils.bitmapToMat(frame,rgba);
            Imgproc.resize(rgba,small,new Size(W,H),0,0,Imgproc.INTER_AREA);
            Imgproc.cvtColor(small,gray,Imgproc.COLOR_RGBA2GRAY);
            gray.get(0,0,current);
        } finally { rgba.release();small.release();gray.release(); }
        Arrays.fill(changed,0);
        int sum=0,peak=0;
        for(int y=0;y<H;y++)for(int x=0;x<W;x++){
            int i=y*W+x, delta=Math.abs((current[i]&255)-(previous[i]&255));
            sum+=delta;
            if(delta>18)peak=Math.max(peak,++changed[y/TILE*(W/TILE)+x/TILE]);
        }
        boolean fastMotion=peak>=100 && sum>12*current.length;
        if(lastInference<0 || peak>=24 || sum>4*current.length)followMotionUntil=seconds+.5;
        double interval=seconds>=followMotionUntil?.59:fastMotion?.105:.19;
        if(lastInference>=0 && seconds-lastInference<interval)return false;
        System.arraycopy(current,0,previous,0,current.length);
        lastInference=seconds;
        return true;
    }
}
