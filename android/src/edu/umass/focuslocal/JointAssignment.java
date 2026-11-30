package edu.umass.focuslocal;

/** STRIDE IdentityAssigner. Boxes are (center x, center y, width, height) in source pixels. */
final class JointAssignment {
    // The source 8x8 Kalman covariance decomposes into four independent 2x2 blocks.
    static final class Filter {
        final double[] box, velocity=new double[4];
        final double[] pp={10,10,10,10}, pv=new double[4], vv={1000,1000,1000,1000};
        Filter(double[] initial){box=initial.clone();}
        double scale(){return Math.pow(Math.max(1,Math.max(box[2],box[3])),2);}
        void predict(boolean decay){
            for(int j=0;j<4;j++){
                if(decay)velocity[j]*=.85;
                box[j]+=velocity[j];
            }
            double q=.01*scale();
            for(int j=0;j<4;j++){
                pp[j]+=2*pv[j]+vv[j]+q;
                pv[j]+=vv[j];
                vv[j]+=q;
            }
        }
        void update(double[] measured){
            double noise=.1*scale();
            for(int j=0;j<4;j++){
                double innovation=measured[j]-box[j], divisor=pp[j]+noise;
                double kp=pp[j]/divisor, kv=pv[j]/divisor;
                box[j]+=kp*innovation;velocity[j]+=kv*innovation;
                vv[j]-=kv*pv[j];pv[j]*=1-kp;pp[j]*=1-kp;
            }
        }
    }
    final Filter[] filters;
    final int[] perm={0,1},coast={0,0},updates={0,0},lastFix={-1000000,-1000000};
    final double[] size;
    boolean flipped;
    JointAssignment(double[] a,double[] b){
        filters=new Filter[]{new Filter(a),new Filter(b)};
        size=new double[]{a[2]*a[3],b[2]*b[3]};
    }
    static double distance(double[] a,double[] b){return Math.hypot(a[0]-b[0],a[1]-b[1])/Math.max(1,Math.hypot(a[2],a[3]));}
    static double iou(double[] a,double[] b){
        double intersection=1;
        for(int i=0;i<2;i++){
            double lo=Math.max(a[i]-a[i+2]/2,b[i]-b[i+2]/2),hi=Math.min(a[i]+a[i+2]/2,b[i]+b[i+2]/2);
            intersection*=Math.max(0,hi-lo);
        }
        double union=a[2]*a[3]+b[2]*b[3]-intersection;
        return union>0?intersection/union:0;
    }
    private static double cost(double[] prediction,double[] box){
        return 1-iou(prediction,box)+Math.min(1,distance(prediction,box));
    }
    double[] plausible(int i,double[] box){
        if(box==null)return null;
        double ratio=box[2]*box[3]/Math.max(1,size[i]);
        return ratio>=.4&&ratio<=2.5?box:null;
    }
    private boolean disagrees(int i,double[] box){
        return box!=null&&iou(filters[i].box,box)<.3&&distance(filters[i].box,box)>.5;
    }
    void predict(){for(int i=0;i<2;i++)filters[i].predict(coast[i]>10);}
    void assign(double[][] boxes){
        flipped=false;
        if(boxes[0]==null||boxes[1]==null)return;
        int a=perm[0],b=perm[1];
        double same=cost(filters[0].box,boxes[a])+cost(filters[1].box,boxes[b]);
        double cross=cost(filters[0].box,boxes[b])+cost(filters[1].box,boxes[a]);
        if(cross+.3<same){perm[0]=b;perm[1]=a;flipped=true;}
    }
    boolean needsCorrection(int i,int frame,double[][] boxes){
        int j=1-i;
        return !flipped&&updates[i]>=5&&frame-lastFix[i]>=5
            &&disagrees(i,plausible(i,boxes[perm[i]]))&&!disagrees(j,plausible(j,boxes[perm[j]]));
    }
    void commit(double[][] boxes){
        for(int i=0;i<2;i++){
            double[] obs=plausible(i,boxes[perm[i]]);
            if(obs==null){coast[i]++;continue;}
            filters[i].update(obs);updates[i]++;coast[i]=0;size[i]=.9*size[i]+.1*obs[2]*obs[3];
        }
    }
}
