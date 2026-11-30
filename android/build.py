"""Build the arm64 Focus Local debug APK from this checkout with JDK 17."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
MAVEN = "https://repo.maven.apache.org/maven2"
DEPENDENCIES = {
    "onnxruntime-android-1.23.2.aar": (
        MAVEN + "/com/microsoft/onnxruntime/onnxruntime-android/1.23.2/onnxruntime-android-1.23.2.aar",
        "82048d1f462218adae4ba76477089ab0ba76093d84f733540066db1a8ba6b827"),
    "opencv-4.12.0.aar": (MAVEN + "/org/opencv/opencv/4.12.0/opencv-4.12.0.aar",
        "f71846a313388d9da667a59be1e921669fcf792d1ba264b3898253ca789bc3f0"),
    "r8-8.6.27.jar": ("https://dl.google.com/dl/android/maven2/com/android/tools/r8/8.6.27/r8-8.6.27.jar",
        "9007144728d47b5f11338c9292d5b74899b6579ad9ddc6942d419e3600c3d6d7"),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dependencies(cache):
    cache.mkdir(exist_ok=True, parents=True)
    for name, (url, expected) in DEPENDENCIES.items():
        path = cache / name
        if path.exists() and digest(path) == expected:
            continue
        print("Downloading", name, flush=True)
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as output:
            temporary = Path(output.name)
        try:
            urllib.request.urlretrieve(url, temporary)
            if digest(temporary) != expected:
                raise ValueError(f"Checksum mismatch for {name}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def prepare_assets(assets):
    assets.mkdir()
    checkpoint = digest(ROOT.parent / "models/edgetam_distilled.pt")
    for group, manifest_name, key in [
        ("stride-distilled", "stride-model.json", "checkpoint_sha256"),
        ("stride-joint", "stride-joint.json", "source_checkpoint_sha256"),
    ]:
        folder = ROOT / "models" / group
        manifest = json.loads((folder / manifest_name).read_text())
        if manifest[key] != checkpoint:
            raise ValueError(f"{manifest_name} does not match the team's checkpoint")
        for name, expected in manifest["assets"].items():
            if digest(folder / name) != expected:
                raise ValueError(f"Checksum mismatch for {name}")
            shutil.copyfile(folder / name, assets / name)
        shutil.copyfile(folder / manifest_name, assets / manifest_name)
    shutil.copytree(ROOT / "web", assets / "web")
    for notice in (ROOT / "third_party").glob("*.txt"):
        shutil.copyfile(notice, assets / notice.name)
    shutil.copyfile(ROOT / "demo/pepper-cans.mp4", assets / "test.mp4")


def build(args, work):
    tools = args.sdk_root / "build-tools/28.0.3"
    platform = args.sdk_root / "platforms/android-28/android.jar"
    suffix = ".exe" if os.name == "nt" else ""
    for required in (platform, tools / ("aapt" + suffix), tools / "core-lambda-stubs.jar"):
        if not required.is_file():
            raise SystemExit(f"Missing {required}. Install the SDK packages listed in android/README.md.")
    cache = args.cache.resolve()
    dependencies(cache)
    prepare_assets(work / "assets")

    def java_path(path):
        path = Path(path).resolve()
        if args.wsl_distro:
            return "/mnt/" + path.drive[0].lower() + path.as_posix()[2:]
        return str(path)

    def jdk(command, *arguments):
        if args.wsl_distro:
            prefix = ["wsl", "-d", args.wsl_distro, "--", command]
        else:
            executable = Path(os.environ["JAVA_HOME"]) / "bin" / (command + suffix) if os.getenv("JAVA_HOME") else command
            prefix = [executable]
        subprocess.run([*prefix, *arguments], check=True)

    jars, native = [], {}
    for aar in sorted(cache / name for name in DEPENDENCIES if name.endswith(".aar")):
        jar = work / (aar.stem + ".jar")
        with ZipFile(aar) as archive:
            jar.write_bytes(archive.read("classes.jar"))
            for member in archive.namelist():
                if member.startswith("jni/arm64-v8a/") and member.endswith(".so"):
                    native["lib/" + member[4:]] = archive.read(member)
        jars.append(jar)

    sep = ":" if args.wsl_distro else os.pathsep
    classes = work / "classes"
    classes.mkdir()
    jdk("javac", "-encoding", "UTF-8", "-source", "8", "-target", "8", "-bootclasspath",
        sep.join(map(java_path, [tools / "core-lambda-stubs.jar", platform])),
        "-classpath", sep.join(map(java_path, jars)), "-d", java_path(classes),
        *map(java_path, sorted((ROOT / "src").rglob("*.java"))))
    program = work / "app.jar"
    with ZipFile(program, "w") as archive:
        for file in classes.rglob("*.class"):
            archive.write(file, file.relative_to(classes).as_posix())
    dex = work / "dex"
    dex.mkdir()
    jdk("java", "-cp", java_path(cache / "r8-8.6.27.jar"), "com.android.tools.r8.D8", "--min-api", "26",
        "--lib", java_path(platform), "--output", java_path(dex), java_path(program), *map(java_path, jars))
    unsigned = work / "unsigned.apk"
    subprocess.run([tools / ("aapt" + suffix), "package", "-f", "-M", ROOT / "AndroidManifest.xml",
                    "-I", platform, "-S", ROOT / "res", "-A", work / "assets", "-0", "onnx", "-F", unsigned], check=True)
    with ZipFile(unsigned, "a", compression=ZIP_DEFLATED) as archive:
        for file in sorted(dex.glob("*.dex")):
            archive.write(file, file.name)
        for name, contents in sorted(native.items()):
            archive.writestr(name, contents)
    aligned = work / "aligned.apk"
    subprocess.run([tools / ("zipalign" + suffix), "-f", "4", unsigned, aligned], check=True)
    key = BUILD / "debug.keystore"
    if not key.exists():
        jdk("keytool", "-genkeypair", "-keystore", java_path(key), "-storepass", "android",
            "-keypass", "android", "-alias", "androiddebugkey", "-keyalg", "RSA", "-keysize", "2048",
            "-validity", "3650", "-dname", "CN=Focus Local Debug")
    signer = java_path(tools / "lib/apksigner.jar")
    signed = work / "signed.apk"
    jdk("java", "-jar", signer, "sign", "--ks", java_path(key), "--ks-pass", "pass:android",
        "--key-pass", "pass:android", "--out", java_path(signed), java_path(aligned))
    jdk("java", "-jar", signer, "verify", "--verbose", java_path(signed))
    destination = BUILD / "Focus-Local.apk"
    signed.replace(destination)
    print(destination, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-root", type=Path, default=os.getenv("ANDROID_HOME") or os.getenv("ANDROID_SDK_ROOT"))
    parser.add_argument("--cache", type=Path, default=BUILD / "downloads")
    parser.add_argument("--wsl-distro", help="On Windows, use JDK 17 from this WSL distribution")
    options = parser.parse_args()
    if not options.sdk_root:
        parser.error("Set ANDROID_HOME or pass --sdk-root")
    if options.wsl_distro and os.name != "nt":
        parser.error("--wsl-distro is for Windows hosts")
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as temp:
        build(options, Path(temp))
