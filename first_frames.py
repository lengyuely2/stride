import cv2, glob, os
os.makedirs("data/first", exist_ok=True)
for p in sorted(glob.glob("data/clips/*")):
    ok, f = cv2.VideoCapture(p).read()
    if not ok: print("can't read", p); continue
    h, w = f.shape[:2]
    if h > 720: f = cv2.resize(f, (int(w * 720 / h), 720))
    h, w = f.shape[:2]
    for x in range(0, w, 50):
        cv2.line(f, (x, 0), (x, h), (0, 255, 0) if x % 100 == 0 else (0, 120, 0), 1)
        if x % 100 == 0: cv2.putText(f, str(x), (x + 2, 15), 0, 0.45, (0, 255, 0), 1)
    for y in range(0, h, 50):
        cv2.line(f, (0, y), (w, y), (0, 255, 0) if y % 100 == 0 else (0, 120, 0), 1)
        if y % 100 == 0: cv2.putText(f, str(y), (2, y - 3), 0, 0.45, (0, 255, 0), 1)
    cv2.imwrite(f"data/first/{os.path.basename(p).rsplit('.',1)[0]}.jpg", f)
print("done")