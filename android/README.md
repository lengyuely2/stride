# STRIDE on Android (Focus Local)

Focus Local tracks a selected object in a saved video or the rear camera preview. Draw a box around one object and the app overlays a red box and a translucent mask as it moves. The Android app decodes the video and runs the model on the tablet. The browser displays the controls and results.

## Tested tablet

| Component | Configuration used for the demos |
| --- | --- |
| Device | Xiaomi Pad 6, model `23043RP34I` |
| Processor and graphics | Qualcomm Snapdragon 870, Adreno 650, `arm64-v8a` |
| Memory and storage | 8 GB RAM (7.43 GiB reported by Android), 256 GB storage |
| Display | 2880 × 1800 pixels |
| Operating system | Android 14 (API 34), Xiaomi HyperOS `2.0.14.0.UMZINXM` |
| App and inference | Focus Local `0.13.0-camera`, ONNX Runtime `1.23.2`, FP32 inference on the CPU |

The APK targets ARM64 devices running Android 8.0 (API 26) or newer. The recordings below were made on the configuration above. [Xiaomi hardware specifications](https://www.mi.com/global/product/xiaomi-pad-6/specs/)

## Build and install

1. On your computer, install Python 3.9 or newer, JDK 17 and the Android SDK. In SDK Manager, install `platforms;android-28`, `build-tools;28.0.3` and `platform-tools`. Set `ANDROID_HOME` to the SDK directory and add its `platform-tools` folder to your PATH so you can run `adb`.
2. Open a terminal at the repository root (the folder containing both `android/` and `models/`). Run the build command.

   ```sh
   python android/build.py
   ```

   The first build downloads and verifies ONNX Runtime, OpenCV and the D8 compiler. The model and pepper-can input video are included in the repository. If the SDK is elsewhere, pass `--sdk-root` followed by its path. On Windows with JDK 17 in WSL, use `python android/build.py --wsl-distro Ubuntu-20.04` from PowerShell. The repository and SDK must be on a drive accessible to WSL.
3. On the tablet, enable **Developer options → USB debugging**. Connect it with a USB data cable, unlock it and accept the USB debugging prompt. Check the connection, then install the APK.

   ```sh
   adb devices
   adb install -r android/build/Focus-Local.apk
   ```

   The tablet should appear as `device` in the first command, and the install should print `Success`.
4. Open **Focus Local** from the tablet's app launcher. Allow camera access if you plan to use the rear camera. The app opens its interface at `http://localhost:8765/` in the tablet's browser. Wait for the video preview to appear.

## Track an object

### Saved video

1. Tap **Test video**. For the included recording, tap **Use pepper-can example**. For a recording from your tablet, tap **Upload your video** and choose a file. H.264 MP4 is recommended. The file is processed locally.
2. Leave **Whole object** selected. In the first frame, drag a box from one corner of the target to the opposite corner. Enclose the entire object and leave the neighboring object outside the box.
3. Tap **Find objects in selection**, inspect the green preview and tap **Choose object 1** (or the candidate that matches your target). If the preview covers the wrong object, close the choices and redraw the box.
4. Tap **Start tracking**. Once processing finishes, tap **Download processed video** to save the MP4 with the tracking overlay.

### Live camera

1. Tap **Camera** and point the rear camera at the target. Tap **Open camera** if the preview is closed.
2. Tap **Freeze & select target**. Draw a box around the object, tap **Find objects in selection**, confirm the matching candidate and tap **Start tracking**.
3. Watch the overlay as the object moves. Live mode uses the latest available frame. Tap **Stop camera** when you are done.

## Run the pepper-can demo

Follow the saved-video steps above and select the can that starts on the left. In the recorded run the selection extended from about (19%, 25%) to (42%, 72%) of the frame, measured from the top left. [Original video](demo/pepper-cans.mp4) · [89-second tablet result](demo/left-can-tracked.mp4)

| Source time | What to look for in the recorded result |
| --- | --- |
| 11.6–14.7 s | The selected can passes behind the other can. The box disappears and returns on the right. |
| 35.9–41.2 s | A book hides the target. The highlight returns when the book moves away. |
| 47.9–49.3 s | A hand covers the target and tracking resumes after it moves. |
| Around 78 s | After the second position change, the box follows the original can back to the left. |

This result comes from the saved-video mode on a Xiaomi Pad 6. Live camera mode takes the latest available frame. A separate test with two clear cookie containers lost the selected target and briefly highlighted background packaging. That test did not isolate the effect of processor speed.

## Cookie-package tracking on the tablet

Both runs use the same 27-second video of two identical cookie packages. Only the initial target selection changes.

- [Watch the left-package run](demo/cookie-left-tracked.mp4). At about 23 s, the right package covers the selected left package. The box returns to the left package when it reappears at about 24.1 s.
- [Watch the right-package run](demo/cookie-right-tracked.mp4). At about 22.4 s, the box disappears as the selected package is lifted and moved to the left. It returns at about 24.6 s, after the package is placed back on the right.

Both packages finish on their original sides.

## Troubleshooting

| What you see | What to do |
| --- | --- |
| `adb devices` shows `unauthorized` | Unlock the tablet, accept the USB debugging prompt and run the command again. |
| Installation reports `INSTALL_FAILED_UPDATE_INCOMPATIBLE` | Android requires the same signing key for an in-place update. Rebuild with the original checkout's `android/build/debug.keystore`, or use a device without the previous installation. |
| The browser shows “Local service unavailable” | Reopen **Focus Local** from the tablet's launcher to start the local service. |
| The camera preview does not open | In Android Settings, allow **Camera** permission for **Focus Local**, then reopen the app and tap **Camera**. |

## Model and tracking code

The PC tracker loads [the team's distilled checkpoint](../models/edgetam_distilled.pt). The Android build verifies that both ONNX manifests refer to the same checkpoint and checks each graph and positional embedding before packaging. ONNX model files are stored uncompressed inside the APK for memory mapping.

- [NativeSession.java](src/edu/umass/focuslocal/NativeSession.java) connects video decoding, the live camera, selection and tracking.
- [WholeObjectTracker.java](src/edu/umass/focuslocal/WholeObjectTracker.java) initializes the silhouette and visual anchor. [FollowLabel.java](src/edu/umass/focuslocal/FollowLabel.java) keeps the selected and competing landmarks separate. [FollowWhole.java](src/edu/umass/focuslocal/FollowWhole.java) fits the object and draws its box and translucent mask.
- [JointTracker.java](src/edu/umass/focuslocal/JointTracker.java) implements the two-object tracking mode.

The existing exports are ready to build. To regenerate them, set up the PC EdgeTAM environment described in the [project README](../readme.md), install `onnx`, `onnxruntime` and `PyYAML`, and run the following commands in that environment from the repository root. The scripts overwrite their respective mobile graphs and parity manifests. The original exports used EdgeTAM revision `7711e012a30a2402c4eaab637bdb00a521302c91` and PyTorch 2.5.1.

```sh
python android/export/export_stride.py
python android/export/export_stride_joint.py
```
