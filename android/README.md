# Focus Local on Android

## Run the pepper-can demo

Open [the recorded tablet result](demo/left-can-tracked.mp4) for the full 89-second run. To reproduce it in the app, tap **Use pepper-can example**, then drag a box around the entire left can in the first frame. The box used in the recorded run extended from about (19%, 25%) to (42%, 72%) of the frame. Tap **Find objects in selection**, confirm **Choose object 1**, leave **Whole object** selected, and tap **Start tracking**. When the run finishes, tap **Download processed video**.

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

## Build and install

Use Python 3.9+, JDK 17 and the Android SDK. Install SDK packages `platforms;android-28`, `build-tools;28.0.3` and `platform-tools` through SDK Manager. Point `ANDROID_HOME` at the SDK directory or supply `--sdk-root`. Run these commands from the repository root with an ARM64 Android 8.0+ device connected and USB debugging enabled.

```sh
python android/build.py
adb install -r android/build/Focus-Local.apk
```

On Windows with the JDK in WSL, run the builder from PowerShell, for example `python android/build.py --wsl-distro Ubuntu-20.04`. The SDK and repository should be on a Windows drive accessible to that distribution. The first build downloads pinned ONNX Runtime and OpenCV Android libraries and the D8 compiler, then verifies their SHA-256 hashes. The mobile graphs and demo input are included in the repository. Each checkout generates a local debug signing key in `android/build/`. Android requires the original signing key to update an existing installation in place.

Launch **Focus Local** on the tablet. The app opens its local browser interface and loads the model. For a physical object, tap **Camera**, aim the rear camera, and tap **Freeze & select target** before drawing the box. Confirm the object, tap **Start tracking**, and use **Stop camera** to release the camera.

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
