package edu.umass.focuslocal;

import android.content.Context;
import android.graphics.Bitmap;
import android.os.SystemClock;
import ai.onnxruntime.OrtException;
import org.opencv.core.*;
import org.opencv.imgproc.Imgproc;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.util.*;

/** Two objects compete for pixels; their memory slots keep their own observations.
 * Identity assignment affects which slot is displayed, never which slot owns a memory. */
final class JointTracker implements AutoCloseable {
    private static final int PIXELS=256*256, MEMORY=512*64;
    private static final int MAX_ANCHORS=4;
    private final LocalModel model;
    private final StrideGraph heads,encodeMemory;
    private final ByteBuffer[] headOut={buf(4*PIXELS),buf(4),buf(4*256),buf(1)};
    private final ByteBuffer prior=buf(PIXELS),priorFlag=buf(1),lowPair=buf(2*PIXELS),clickFlag=buf(1),stored=buf(2*MEMORY);
    private static ByteBuffer buf(int n){return LocalModel.buffer(n);}
    private static ByteBuffer put(ByteBuffer b,float[] a){b.rewind();b.asFloatBuffer().put(a);return b;}
    private static ByteBuffer scalar(ByteBuffer b,float value){b.putFloat(0,value);return b;}
    private static float[] slice(ByteBuffer b,int start,int len){
        FloatBuffer f=b.asFloatBuffer();f.position(start);float[] result=new float[len];f.get(result);return result;
    }
    static final class Prediction {
        final float[] mask,pointer;final float score,logit;
        Prediction(float[] m,float[] p,float s,float l){mask=m;pointer=p;score=s;logit=l;}
    }
    static final class Frame {
        boolean[][] masks;double[][] boxes;int targetSlot,frame,memories;
        int corrections,reacquisitions;boolean flipped;double matchScale,matchScore;long elapsed;
    }
    private static final class Entry {
        final int frame;final float[][] spatial,pointer;
        Entry(int index,float[][] spatial,Prediction[] heads){
            frame=index;this.spatial=spatial;pointer=new float[][]{heads[0].pointer,heads[1].pointer};
        }
    }
    private final ArrayList<Entry> anchors=new ArrayList<>(),recent=new ArrayList<>();
    private Mat refImage,refMask;private Rect refBounds;
    private final int[] lastReacq={-100000,-100000};
    private final int[] lastMissing={-100000,-100000};
    private int index,w,h,fixes,maxFix;
    private boolean boxMode;
    private JointAssignment assignment;
    private double matchScore,matchScale;

    JointTracker(Context c,LocalModel m)throws IOException,OrtException{
        model=m;
        heads=new StrideGraph(c,"joint_heads",new String[]{"features","high1","high2","coords","labels","previous","use_prior"},
            new long[][]{},new String[]{"masks","scores","pointers","object_logit"},
            new long[][]{{1,4,256,256},{1,4},{1,4,256},{1,1}});
        try{encodeMemory=new StrideGraph(c,"joint_memory",new String[]{"raw","low","is_click"},
            new long[][]{{1,64,64,256},{2,1,256,256},{1}},new String[]{"stored"},new long[][]{{2,512,64}});
        }catch(IOException|OrtException|RuntimeException e){heads.close();throw e;}
    }
    void reset(){
        anchors.clear();recent.clear();assignment=null;index=0;fixes=0;Arrays.fill(lastReacq,-100000);Arrays.fill(lastMissing,-100000);
        if(refImage!=null){refImage.release();refImage=null;}
        if(refMask!=null){refMask.release();refMask=null;}
    }
    private Prediction decode(ByteBuffer pix,float[] xy,float[] labels,float[] old,boolean whole){
        int n=labels.length;
        ByteBuffer points=put(buf(xy.length),xy),lbl=put(buf(n),labels);
        if(old!=null)put(prior,old);
        heads.run(new ByteBuffer[]{pix,model.high1,model.high2,points,lbl,prior,scalar(priorFlag,old==null?0:1)},headOut,
            new long[][]{{1,64,64,256},{1,32,256,256},{1,64,128,128},{1,n,2},{1,n},{1,1,256,256},{1}});
        float[] scores=slice(headOut[1],0,4);int k=0;
        if(n==1){
            k=1;for(int j=2;j<4;j++)if(scores[j]>scores[k])k=j;
            if(whole){
                double[] area=new double[4];area[0]=-1;
                for(int j=1;j<4;j++){
                    Mat mask=JointVision.binary(slice(headOut[0],j*PIXELS,PIXELS),256,256);
                    Mat part=JointVision.component(mask,xy[0]*256,xy[1]*256);
                    double fraction=Core.countNonZero(part)/(double)PIXELS;area[j]=fraction<.25?fraction:-1;
                    mask.release();part.release();
                }
                int big=1,valid=0;
                for(int j=1;j<4;j++){if(area[j]>area[big])big=j;if(area[j]>0)valid++;}
                if(scores[big]<.6&&valid>1)area[big]=-1;
                big=1;for(int j=2;j<4;j++)if(area[j]>area[big])big=j;
                if(area[big]>=0)k=big;
            }
        }
        return new Prediction(slice(headOut[0],k*PIXELS,PIXELS),slice(headOut[2],k*256,256),scores[k],headOut[3].getFloat(0));
    }
    private ByteBuffer condition(int slot)throws OrtException{
        int n=anchors.size(),nr=0;
        for(Entry e:recent)if(e.frame>=index-6)nr++;
        float[] mem=new float[(n+nr)*MEMORY],pos=new float[mem.length],ptr=new float[(n+recent.size())*256];
        int i=0;
        for(Entry e:anchors){
            System.arraycopy(e.spatial[slot],0,mem,i*MEMORY,MEMORY);model.temporalModel().positions(pos,i*MEMORY,6);
            System.arraycopy(e.pointer[slot],0,ptr,i*256,256);i++;
        }
        int first=recent.size()-nr;
        for(int j=first;j<recent.size();j++){
            Entry e=recent.get(j);System.arraycopy(e.spatial[slot],0,mem,i*MEMORY,MEMORY);
            model.temporalModel().positions(pos,i*MEMORY,Math.min(5,index-e.frame-1));i++;
        }
        for(int j=0;j<recent.size();j++)System.arraycopy(recent.get(recent.size()-1-j).pointer[slot],0,ptr,(n+j)*256,256);
        return model.temporalModel().attend(model.raw,mem,pos,ptr,SystemClock.elapsedRealtime());
    }
    private void remember(Prediction[] observations,boolean isAnchor){
        FloatBuffer low=lowPair.asFloatBuffer();low.put(observations[0].mask);low.put(observations[1].mask);
        encodeMemory.run(new ByteBuffer[]{model.raw,lowPair,scalar(clickFlag,isAnchor?1:0)},new ByteBuffer[]{stored});
        float[][] spatial={slice(stored,0,MEMORY),slice(stored,MEMORY,MEMORY)};
        for(float[] features:spatial)for(int i=0;i<features.length;i++){
            int bits=Float.floatToRawIntBits(features[i]);
            features[i]=Float.intBitsToFloat((bits+0x7fff+((bits>>>16)&1))&0xffff0000);
        }
        Entry entry=new Entry(index,spatial,observations);
        if(isAnchor){
            anchors.add(entry);
            if(anchors.size()>MAX_ANCHORS)anchors.remove(1); // Always keep the original object.
        }else recent.add(entry);
        while(!recent.isEmpty()&&recent.get(0).frame<=index-15)recent.remove(0);
    }
    private Frame observations(Prediction[] preds){
        Frame res=new Frame();res.masks=new boolean[2][PIXELS];res.boxes=new double[2][];
        Mat[] high={new Mat(),new Mat()};
        for(int s=0;s<2;s++){
            Mat lo=new Mat(256,256,CvType.CV_32F);lo.put(0,0,preds[s].mask);
            Imgproc.resize(lo,high[s],new Size(w,h));lo.release();
        }
        try{
            for(int s=0;s<2;s++){
                float[] logits=preds[s].mask,other=preds[1-s].mask;
                for(int j=0;j<PIXELS;j++)res.masks[s][j]=logits[j]>0&&(s==0?logits[j]>=other[j]:logits[j]>other[j]);
                Mat win=new Mat(),pos=new Mat();
                Core.compare(high[s],high[1-s],win,s==0?Core.CMP_GE:Core.CMP_GT);Core.compare(high[s],new Scalar(0),pos,Core.CMP_GT);
                Core.bitwise_and(win,pos,win);res.boxes[s]=JointVision.box(JointVision.bounds(win));win.release();pos.release();
            }
        }finally{high[0].release();high[1].release();}
        return res;
    }
    Frame start(Bitmap image,float[] prompt,boolean box,double duration)throws OrtException{
        reset();long t=SystemClock.elapsedRealtime();w=image.getWidth();h=image.getHeight();boxMode=box;
        maxFix=duration>0?Math.max(10,(int)(duration*15)/20):Integer.MAX_VALUE;
        model.encodeFrame(image);
        float x=(prompt[0]+prompt[2])*.5f,y=(prompt[1]+prompt[3])*.5f;
        Prediction target=box?decode(model.initialFeatures,prompt,new float[]{2,3},null,false)
                :decode(model.initialFeatures,new float[]{x,y},new float[]{1},null,true);
        Mat binary=JointVision.binary(target.mask,w,h);
        refMask=JointVision.component(binary,x*w,y*h);binary.release();refImage=JointVision.rgb(image);refBounds=JointVision.bounds(refMask);
        if(refBounds.empty())throw new IllegalStateException("No initial target. Tap the object again.");
        JointVision.Match m=JointVision.find(refImage,refImage,refBounds,true,null,.5);
        if(m==null)throw new IllegalStateException("No similar second object found. Select a different target or use single-object mode.");
        matchScore=m.score;matchScale=m.scale;
        Mat twin=JointVision.transfer(refMask,refBounds,m);
        Prediction twinPrediction;
        try{
            twin.setTo(new Scalar(0),refMask);
            twinPrediction=promptTwin(model.initialFeatures,twin,JointVision.box(refBounds));
        }finally{twin.release();}
        Prediction[] p={target,twinPrediction};
        Frame f=observations(p);
        if(f.boxes[0]!=null&&f.boxes[1]!=null)assignment=new JointAssignment(f.boxes[0],f.boxes[1]);
        remember(p,true);return finish(f,t);
    }
    private Frame finish(Frame f,long start){
        f.frame=index;f.targetSlot=assignment==null?0:assignment.perm[0];
        f.memories=anchors.size()+Math.min(6,recent.size());f.matchScore=matchScore;f.matchScale=matchScale;
        f.elapsed=SystemClock.elapsedRealtime()-start;return f;
    }
    private Prediction promptTwin(ByteBuffer features,Mat candidate,double[] other){
        float[] points=JointVision.prompts(candidate,other);
        if(!boxMode)return decode(features,points,new float[]{1,1,1,0},null,false);
        Rect r=JointVision.bounds(candidate);
        float[] xy=new float[12];
        xy[0]=(float)r.x/w;xy[1]=(float)r.y/h;
        xy[2]=(float)(r.x+r.width)/w;xy[3]=(float)(r.y+r.height)/h;
        System.arraycopy(points,0,xy,4,points.length);
        return decode(features,xy,new float[]{2,3,1,1,1,0},null,false);
    }
    private int overlappingIdentity(Frame f){
        double[] a=f.boxes[assignment.perm[0]],b=f.boxes[assignment.perm[1]];
        if(a==null||b==null)return -1;
        double w=Math.max(0,Math.min(a[0]+a[2]/2,b[0]+b[2]/2)-Math.max(a[0]-a[2]/2,b[0]-b[2]/2));
        double h=Math.max(0,Math.min(a[1]+a[3]/2,b[1]+b[3]/2)-Math.max(a[1]-a[3]/2,b[1]-b[3]/2));
        if(w*h<.75*Math.min(a[2]*a[3],b[2]*b[3]))return -1;
        if(lastMissing[0]!=lastMissing[1])return lastMissing[0]>lastMissing[1]?0:1;
        return a[2]*a[3]<b[2]*b[3]?0:1;
    }
    private void showSingleVisible(Frame f,int hidden){
        int k=assignment.perm[hidden],j=1-k;
        for(int z=0;z<PIXELS;z++){f.masks[j][z]|=f.masks[k][z];f.masks[k][z]=false;}
        f.boxes[k]=null;
    }
    private int reacquire(Bitmap image,Frame obs,Prediction[] p,int merged)throws OrtException{
        for(int i=0;i<2;i++){
            int j=1-i,k=assignment.perm[i];
            boolean collision=merged==i;
            if(obs.boxes[assignment.perm[j]]==null||index-lastReacq[i]<(collision?4:12))continue;
            if(!collision && (obs.boxes[k]!=null || assignment.coast[i]<6))continue;
            lastReacq[i]=index;Mat rgb=JointVision.rgb(image);JointVision.Match m;
            double[] other=obs.boxes[assignment.perm[j]];
            try{m=JointVision.find(rgb,refImage,refBounds,false,other,collision?.65:.6);}finally{rgb.release();}
            double[] predicted=assignment.filters[i].box;
            if(m==null)continue;
            boolean near=Math.hypot(m.x-predicted[0],m.y-predicted[1])<=1.5*Math.max(1,Math.hypot(predicted[2],predicted[3]));
            if(!collision && !near && (assignment.coast[i]<15 || m.score<.8))continue;
            Mat transferred=JointVision.transfer(refMask,refBounds,m);
            try{
                if(Core.countNonZero(transferred)==0)continue;
                Prediction candidate=promptTwin(model.initialFeatures,transferred,other);
                Prediction[] trial=p.clone();trial[k]=candidate;
                double[] visible=observations(trial).boxes[k];
                if(visible==null||JointAssignment.iou(visible,JointVision.box(JointVision.bounds(transferred)))<.35
                   ||JointAssignment.iou(visible,other)>.35)continue;
                p[k]=candidate;
                assignment.filters[i]=new JointAssignment.Filter(visible);
                assignment.coast[i]=0;assignment.updates[i]=0;assignment.size[i]=visible[2]*visible[3];
            }finally{transferred.release();}
            return 1;
        }
        return 0;
    }
    Frame next(Bitmap image)throws OrtException{
        long t=SystemClock.elapsedRealtime();index++;model.encodeFrame(image);
        // Only six non-conditioning spatial frames are eligible, even around corrections.
        Prediction[] p=new Prediction[2];
        for(int s=0;s<2;s++)p[s]=decode(condition(s),new float[]{0,0},new float[]{-1},null,false);
        Frame obs=observations(p);
        int corrected=0,found=0;
        if(assignment==null){
            if(obs.boxes[0]!=null&&obs.boxes[1]!=null)assignment=new JointAssignment(obs.boxes[0],obs.boxes[1]);
        }else{
            for(int i=0;i<2;i++)if(obs.boxes[assignment.perm[i]]==null)lastMissing[i]=index;
            int merged=overlappingIdentity(obs);
            if(fixes<maxFix)found=reacquire(image,obs,p,merged);
            if(found>0){fixes+=found;obs=observations(p);}
            else if(merged>=0)showSingleVisible(obs,merged);
            assignment.predict();assignment.assign(obs.boxes);
            for(int i=0;i<2&&fixes+corrected<maxFix;i++)if(assignment.needsCorrection(i,index,obs.boxes)){
                int k=assignment.perm[i];double[] pred=assignment.filters[i].box,bad=obs.boxes[k];
                float[] xy={(float)(pred[0]/w),(float)(pred[1]/h),(float)(bad[0]/w),(float)(bad[1]/h)};
                Prediction candidate=decode(condition(k),xy,new float[]{1,0},p[k].mask,false);
                Prediction[] trial=p.clone();trial[k]=candidate;
                double[] visible=observations(trial).boxes[k];
                assignment.lastFix[i]=index;
                if(visible!=null&&JointAssignment.iou(pred,visible)>JointAssignment.iou(pred,bad)+.03){
                    p[k]=candidate;corrected++;
                }
            }
            if(corrected>0){fixes+=corrected;obs=observations(p);assignment.assign(obs.boxes);}
            assignment.commit(obs.boxes);obs.flipped=assignment.flipped;
        }
        remember(p,corrected+found>0);obs.corrections=corrected;obs.reacquisitions=found;
        return finish(obs,t);
    }
    public void close(){reset();heads.close();encodeMemory.close();}
}
