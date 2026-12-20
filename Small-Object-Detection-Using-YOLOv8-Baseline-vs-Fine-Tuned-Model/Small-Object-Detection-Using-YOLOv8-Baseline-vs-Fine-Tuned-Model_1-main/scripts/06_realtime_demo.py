"""
Step 6 - Real-time detection demo with the fine-tuned model.

Reads frames from a live source (webcam index, video file, RTSP/HTTP stream or
a folder of sequential frames), runs best.pt frame-by-frame, draws boxes with
class labels + confidence and the measured FPS, shows the window live and
records exactly what is shown to an .mp4 file.

Examples:
    python scripts/06_realtime_demo.py --source 0                      # laptop webcam
    python scripts/06_realtime_demo.py --source drone_clip.mp4
    python scripts/06_realtime_demo.py --source datasets/VisDrone-VID/sequences/uav0000137_00458_v --seconds 20
    Press q to stop.
"""
import argparse
import time
from collections import deque
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
COLORS = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207),
          (10, 249, 72), (23, 204, 146), (134, 219, 61), (52, 147, 26), (187, 212, 0)]


class FolderStream:
    """Plays a folder of sequential frames like a live camera: the stream advances in
    wall-clock time, so frames the detector is too slow for are dropped."""
    def __init__(self, folder, fps):
        self.files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".png"))
        self.t0, self.last, self.fps = None, -1, fps

    def read(self):
        if self.t0 is None:
            self.t0 = time.perf_counter()
        i = int((time.perf_counter() - self.t0) * self.fps)
        if i == self.last:  # wait for the next new frame, as a camera does
            i += 1
            time.sleep(max(0.0, self.t0 + i / self.fps - time.perf_counter()))
        self.last = i
        if i >= len(self.files):
            return False, None
        return True, cv2.imread(str(self.files[i]))

    def get(self, _):
        return self.fps

    def release(self):
        pass


class Viewer:
    """Live preview window. Uses Tkinter, so it also works with OpenCV builds that
    ship without GUI support (opencv-python-headless)."""
    def __init__(self, title):
        import tkinter as tk
        self.root = tk.Tk()
        self.root.title(title)
        self.label = tk.Label(self.root)
        self.label.pack()
        self.open = True
        self.root.bind("q", lambda _e: self.close())
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def close(self):
        self.open = False

    def show(self, bgr):
        from PIL import Image, ImageTk
        self.img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        self.label.configure(image=self.img)
        self.root.update()
        return self.open


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "weights" / "best.pt"))
    ap.add_argument("--source", default="0", help="webcam index, video path/URL, or frame folder")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--seconds", type=float, default=20, help="stop recording after N seconds of output video")
    ap.add_argument("--out", default=str(ROOT / "demo" / "realtime_demo.mp4"))
    ap.add_argument("--stream-fps", type=float, default=25, help="playback rate of a frame folder")
    ap.add_argument("--no-show", action="store_true", help="do not open a preview window")
    ap.add_argument("--width", type=int, default=1280, help="output video width")
    args = ap.parse_args()

    model = YOLO(args.weights)
    src = int(args.source) if args.source.isdigit() else args.source
    cap = FolderStream(src, args.stream_fps) if isinstance(src, str) and Path(src).is_dir() else cv2.VideoCapture(src)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    ok, first = cap.read()  # warm up the model before the clock starts
    if ok:
        for _ in range(3):
            model.predict(first, imgsz=args.imgsz, conf=args.conf, verbose=False)
    if isinstance(cap, FolderStream):
        cap.t0, cap.last = None, -1
    viewer = None if args.no_show else Viewer("YOLOv8 VisDrone real-time demo (q to quit)")
    frames, times, n = [], deque(maxlen=30), 0
    t_start = t_prev = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        # FPS of the complete loop (read + inference + drawing), averaged over 30 frames
        now = time.perf_counter()
        times.append(now - t_prev)
        t_prev = now
        fps = len(times) / sum(times)

        h, w = frame.shape[:2]
        s = args.width / w
        vis = cv2.resize(frame, (args.width, int(h * s)))
        for (x1, y1, x2, y2), c, cf in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
            col = COLORS[c % 10]
            p1, p2 = (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s))
            cv2.rectangle(vis, p1, p2, col, 2)
            cv2.putText(vis, f"{r.names[c]} {cf:.2f}", (p1[0], max(p1[1] - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        hud = f"Fine-tuned YOLOv8n (VisDrone) | FPS: {fps:5.1f} | objects: {len(r.boxes)} | CPU @ {args.imgsz}px"
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(vis, hud, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)

        frames.append(vis)
        n += 1
        if not args.no_show:
            if not viewer.show(vis):
                break
        if time.perf_counter() - t_start >= args.seconds:
            break
    cap.release()
    el = time.perf_counter() - t_start
    # the recording is written at the frame rate the detector actually achieved,
    # so playback speed == real-time speed of the live run (no speed-up / editing)
    if frames:
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), n / el, (frames[0].shape[1], frames[0].shape[0]))
        for f in frames:
            writer.write(f)
        writer.release()
    print(f"Processed {n} frames in {el:.1f}s -> {n / el:.1f} FPS end-to-end. Saved {args.out}")


if __name__ == "__main__":
    main()
