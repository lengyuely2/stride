package edu.umass.focuslocal;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import ai.onnxruntime.*;
import java.io.*;
import java.nio.*;
import java.nio.channels.FileChannel;
import java.util.*;

/** Runs the FP32 weights mapped directly from the currently installed APK. */
final class StrideGraph implements AutoCloseable {
    private static final OrtEnvironment ENV = OrtEnvironment.getEnvironment();
    private final OrtSession session;
    private final String[] inputs, outputs;
    private final long[][] inputShapes, outputShapes;

    static OrtSession open(Context context, String name) throws IOException, OrtException {
        try (AssetFileDescriptor fd = context.getAssets().openFd(name + ".onnx");
             FileInputStream stream = new FileInputStream(fd.getFileDescriptor());
             OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            ByteBuffer model = stream.getChannel().map(FileChannel.MapMode.READ_ONLY,
                    fd.getStartOffset(), fd.getDeclaredLength());
            options.setIntraOpNumThreads(4);
            options.setInterOpNumThreads(1);
            options.setCPUArenaAllocator(false);
            options.setMemoryPatternOptimization(false);
            return ENV.createSession(model, options);
        }
    }

    StrideGraph(Context context, String name, String[] inputs, long[][] inputShapes,
                String[] outputs, long[][] outputShapes) throws IOException, OrtException {
        this.inputs = inputs;
        this.outputs = outputs;
        this.inputShapes = inputShapes;
        this.outputShapes = outputShapes;
        session = open(context, name);
    }

    private static void bind(Map<String,OnnxTensor> map, String[] names, long[][] shapes,
                             ByteBuffer[] buffers) throws OrtException {
        for (int i = 0; i < names.length; ++i) {
            buffers[i].rewind();
            map.put(names[i], OnnxTensor.createTensor(ENV, buffers[i].asFloatBuffer(), shapes[i]));
        }
    }

    void run(ByteBuffer[] in, ByteBuffer[] out) {
        run(in,out,inputShapes);
    }

    void run(ByteBuffer[] in, ByteBuffer[] out, long[][] shapes) {
        Map<String,OnnxTensor> feeds = new LinkedHashMap<>(), results = new LinkedHashMap<>();
        try {
            bind(feeds, inputs, shapes, in);
            bind(results, outputs, outputShapes, out);
            try (OrtSession.Result ignored = session.run(feeds, results)) {
                // Caller-owned direct buffers already contain the outputs.
            }
        } catch (OrtException e) {
            throw new IllegalStateException("STRIDE inference failed", e);
        } finally {
            for (OnnxTensor t : feeds.values()) t.close();
            for (OnnxTensor t : results.values()) t.close();
        }
    }

    public void close() {
        try { session.close(); } catch (OrtException e) { android.util.Log.w("FocusLocal", "Close model", e); }
    }
}
