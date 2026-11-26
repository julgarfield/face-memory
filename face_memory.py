"""Local-first webcam face recognition with automatic unknown-person enrollment.

OpenCV YuNet detects faces; SFace converts an aligned face into a 128D vector.
The vectors and face thumbnails live in a local SQLite database / folder.
Run `python face_memory.py --help` for all commands.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import html
import os
from pathlib import Path
import platform
import secrets
import sqlite3
import sys
import time
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen
import webbrowser

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PHOTOS = DATA / "photos"
MODELS = ROOT / "models"
DB_PATH = DATA / "profiles.sqlite3"

# Models are published by OpenCV Zoo. They download ONLY on first camera run.
MODEL_URLS = {
    "face_detection_yunet_2023mar.onnx": (
        "https://huggingface.co/opencv/opencv_zoo/resolve/main/"
        "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://huggingface.co/opencv/opencv_zoo/resolve/main/"
        "models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
    ),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize(vector: np.ndarray) -> np.ndarray:
    """Normalize a face embedding for dot-product cosine comparison."""
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-10:
        raise ValueError("Face embedding has zero length")
    return vector / norm


class FaceDB:
    """All identities and their face vectors, stored *only* on this computer."""

    def __init__(self, db_path: Path = DB_PATH):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.photos_dir = self.path.parent / "photos"
        self.photos_dir.mkdir(exist_ok=True)
        self.conn = sqlite3.connect(self.path, timeout=15)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS face_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER NOT NULL
                    REFERENCES profiles(id) ON DELETE CASCADE,
                embedding BLOB NOT NULL
            );
        """)

    def close(self) -> None:
        self.conn.close()

    def list_profiles(self) -> list[sqlite3.Row]:
        return list(self.conn.execute(
            "SELECT p.id, p.name, p.created_at, "
            "COUNT(s.id) AS samples FROM profiles p "
            "LEFT JOIN face_samples s ON s.profile_id=p.id "
            "GROUP BY p.id ORDER BY p.id DESC"
        ))

    def get_profile(self, profile_id: int) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT id, name, created_at FROM profiles WHERE id=?", (profile_id,)
        ).fetchone()

    def all_embeddings(self) -> dict[int, list[np.ndarray]]:
        result: dict[int, list[np.ndarray]] = {}
        for row in self.conn.execute(
            "SELECT profile_id, embedding FROM face_samples"
        ):
            vector = np.frombuffer(row["embedding"], dtype=np.float32).copy()
            result.setdefault(row["profile_id"], []).append(normalize(vector))
        return result

    def add_unknown(self, vectors: list[np.ndarray], face_crop: np.ndarray) -> int:
        """Create a stable numbered unknown profile and representative thumbnail."""
        if not vectors or face_crop.size == 0:
            raise ValueError("Need samples and a face crop to enroll")
        with self.conn:
            cursor = self.conn.execute(
                "INSERT INTO profiles(name, created_at) VALUES(NULL, ?)", (utc_now(),)
            )
            profile_id = int(cursor.lastrowid)
            for vector in vectors:
                emb = normalize(vector)
                self.conn.execute(
                    "INSERT INTO face_samples(profile_id, embedding) VALUES(?, ?)",
                    (profile_id, emb.tobytes()),
                )
            image_path = self.photo_path(profile_id)
            if not cv2.imwrite(str(image_path), face_crop):
                raise IOError(f"Could not save face preview to {image_path}")
        return profile_id

    def set_name(self, profile_id: int, name: str) -> bool:
        name = " ".join(name.strip().split())
        if not name or len(name) > 80:
            raise ValueError("Name must be between 1 and 80 characters")
        with self.conn:
            result = self.conn.execute(
                "UPDATE profiles SET name=? WHERE id=?", (name, profile_id)
            )
        return result.rowcount > 0

    def delete(self, profile_id: int) -> bool:
        with self.conn:
            result = self.conn.execute("DELETE FROM profiles WHERE id=?", (profile_id,))
        if result.rowcount:
            self.photo_path(profile_id).unlink(missing_ok=True)
        return result.rowcount > 0

    def photo_path(self, profile_id: int) -> Path:
        return self.photos_dir / f"{profile_id:06d}.jpg"


@dataclass
class Candidate:
    """Unconfirmed unknown face; not saved to disk until seen repeatedly."""

    key: int
    first_seen: float
    last_seen: float
    last_counted: float
    embeddings: list[np.ndarray] = field(default_factory=list)
    crop: np.ndarray | None = None

    def mean_embedding(self) -> np.ndarray:
        return normalize(np.mean(self.embeddings, axis=0))


class FaceMemory:
    """Match existing profiles, or accumulate observations of a new person."""

    def __init__(self, db: FaceDB, threshold: float = 0.45,
                 candidate_threshold: float = 0.43, required_sightings: int = 7):
        self.db = db
        self.threshold = threshold
        self.candidate_threshold = candidate_threshold
        self.required_sightings = required_sightings
        self.candidates: dict[int, Candidate] = {}
        self.next_candidate_id = 1
        self.last_refresh = 0.0
        self.reload()

    def reload(self) -> None:
        self.known = self.db.all_embeddings()
        self.names = {row["id"]: row["name"] for row in self.db.list_profiles()}
        self.last_refresh = time.monotonic()

    def refresh_if_needed(self) -> None:
        # Also picks up naming/deleting performed through the separate web UI.
        if time.monotonic() - self.last_refresh > 1.0:
            self.reload()

    def _match_known(self, vector: np.ndarray, used: set[int]) -> int | None:
        best_id, best_similarity = None, self.threshold
        for profile_id, samples in self.known.items():
            if profile_id in used:
                continue
            similarity = max(float(np.dot(vector, emb)) for emb in samples)
            if similarity >= best_similarity:
                best_id, best_similarity = profile_id, similarity
        return best_id

    def _match_candidate(self, vector: np.ndarray, used: set[int]) -> Candidate | None:
        best, best_similarity = None, self.candidate_threshold
        for candidate in self.candidates.values():
            if candidate.key in used:
                continue
            similarity = float(np.dot(vector, candidate.mean_embedding()))
            if similarity >= best_similarity:
                best, best_similarity = candidate, similarity
        return best

    def expire_candidates(self, now: float) -> None:
        for key, candidate in list(self.candidates.items()):
            if now - candidate.last_seen > 3.0:
                del self.candidates[key]

    def observe(self, raw_vector: np.ndarray, crop: np.ndarray, now: float,
                used_profiles: set[int], used_candidates: set[int]) -> tuple[str, bool]:
        """Return (display label, is_saved_profile).

        The two used-* sets must be new for each video frame so separate faces
        cannot accidentally claim the same profile/candidate in one frame.
        """
        vector = normalize(raw_vector)
        profile_id = self._match_known(vector, used_profiles)
        if profile_id is not None:
            used_profiles.add(profile_id)
            return (self.names.get(profile_id) or f"Unknown #{profile_id}", True)

        candidate = self._match_candidate(vector, used_candidates)
        if candidate is None:
            key = self.next_candidate_id
            self.next_candidate_id += 1
            candidate = Candidate(
                key=key, first_seen=now, last_seen=now, last_counted=now,
                embeddings=[vector], crop=crop.copy(),
            )
            self.candidates[key] = candidate
        else:
            candidate.last_seen = now
            # Limit samples and avoid enrolling a profile from a burst of frames.
            if now - candidate.last_counted >= 0.12:
                candidate.embeddings.append(vector)
                candidate.embeddings = candidate.embeddings[-12:]
                candidate.last_counted = now
                candidate.crop = crop.copy()
        used_candidates.add(candidate.key)

        if (len(candidate.embeddings) >= self.required_sightings
                and now - candidate.first_seen >= 0.7):
            profile_id = self.db.add_unknown(candidate.embeddings, candidate.crop)
            self.known[profile_id] = [normalize(v) for v in candidate.embeddings]
            self.names[profile_id] = None
            used_profiles.add(profile_id)
            del self.candidates[candidate.key]
            print(f"New face saved as Unknown #{profile_id}. Open the manager to name it.")
            return f"Unknown #{profile_id}", True
        return "Unknown (learning...) ", False


def ensure_models() -> tuple[Path, Path]:
    MODELS.mkdir(exist_ok=True)
    paths = []
    for filename, url in MODEL_URLS.items():
        path = MODELS / filename
        # Refuse tiny LFS-pointer / HTML files; they aren't usable ONNX models.
        minimum_bytes = 100_000 if "yunet" in filename else 1_000_000
        if not path.exists() or path.stat().st_size < minimum_bytes:
            print(f"Downloading OpenCV model: {filename}")
            tmp = path.with_suffix(".download")
            try:
                request = Request(url, headers={"User-Agent": "FaceMemory/1.0"})
                with urlopen(request, timeout=60) as response, tmp.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                if tmp.stat().st_size < minimum_bytes:
                    raise RuntimeError("Downloaded file is too small to be a model")
                tmp.replace(path)
            except Exception as exc:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Could not download {filename}: {exc}\n"
                    f"Download it manually from {url} and place it in {MODELS}"
                ) from exc
        paths.append(path)
    return paths[0], paths[1]


def crop_face(frame: np.ndarray, face: np.ndarray) -> np.ndarray:
    x, y, w, h = [int(v) for v in face[:4]]
    pad = int(max(w, h) * 0.22)
    height, width = frame.shape[:2]
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(width, x + w + pad), min(height, y + h + pad)
    return frame[y1:y2, x1:x2].copy()


def draw_face(frame: np.ndarray, face: np.ndarray, label: str, saved: bool) -> None:
    x, y, w, h = [int(v) for v in face[:4]]
    color = (80, 200, 90) if saved else (0, 190, 255)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.62
    label = label.strip()
    (tw, th), baseline = cv2.getTextSize(label, font, scale, 2)
    text_x, text_y = max(0, x), max(th + baseline + 8, y - 7)
    cv2.rectangle(frame, (text_x, text_y - th - 7),
                  (text_x + tw + 10, text_y + baseline + 3), color, -1)
    cv2.putText(frame, label, (text_x + 5, text_y), font, scale, (0, 0, 0), 2)


def run_camera(args: argparse.Namespace) -> None:
    yunet_path, sface_path = ensure_models()
    detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (640, 480), 0.88, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
    backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY
    camera = cv2.VideoCapture(args.camera_index, backend)
    if not camera.isOpened():
        raise RuntimeError(
            "Camera did not open. Check macOS System Settings > Privacy & Security > "
            "Camera, close other camera apps, or try --camera-index 1."
        )
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    db = FaceDB()
    memory = FaceMemory(db, threshold=args.threshold,
                        candidate_threshold=args.candidate_threshold)
    print("Camera started. Press Q or Esc to quit. Run 'python face_memory.py manage' "
          "in another terminal to name profiles.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Camera frame unavailable.")
                break
            frame = cv2.flip(frame, 1)  # Familiar mirrored preview.
            preview = frame.copy()  # Draw on a copy, not on the image fed to the model.
            memory.refresh_if_needed()
            now = time.monotonic()
            memory.expire_candidates(now)
            height, width = frame.shape[:2]
            detector.setInputSize((width, height))
            _, faces = detector.detect(frame)
            used_profiles: set[int] = set()
            used_candidates: set[int] = set()

            if faces is not None:
                # Larger faces first, so they get first chance at a saved identity.
                for face in sorted(faces, key=lambda f: f[2] * f[3], reverse=True):
                    face_width, face_height = float(face[2]), float(face[3])
                    crop = crop_face(frame, face)
                    if crop.size == 0:
                        continue
                    if min(face_width, face_height) < 65:
                        draw_face(preview, face, "Face too small", False)
                        continue
                    try:
                        aligned = recognizer.alignCrop(frame, face)
                        vector = recognizer.feature(aligned)
                        label, saved = memory.observe(
                            vector, crop, now, used_profiles, used_candidates
                        )
                    except cv2.error as exc:
                        print(f"Skipped a problematic face: {exc}", file=sys.stderr)
                        continue
                    draw_face(preview, face, label, saved)

            cv2.putText(preview, "Q: quit  |  Profiles: python face_memory.py manage",
                        (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, (255, 255, 255), 2)
            cv2.imshow("Face Memory (local)", preview)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        db.close()


# No Flask or JavaScript framework needed: just a tiny localhost dashboard.
DASHBOARD_CSS = """
:root{font-family:system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
color:#172128;background:#f7f8f9}*{box-sizing:border-box}
body{max-width:1100px;margin:45px auto;padding:0 24px}
h1{font-size:2.2rem;letter-spacing:-.06em;margin:0 0 8px}
p{color:#62707a;line-height:1.55}.grid{display:grid;
grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:18px;margin-top:25px}
.card{background:white;border:1px solid #e2e7eb;border-radius:16px;overflow:hidden}
.card img{display:block;width:100%;height:210px;object-fit:cover;background:#eee}
.details{padding:18px}.name{font-weight:700;font-size:1.12rem;margin-bottom:3px}
.sub{color:#78828a;font-size:.85rem;margin-bottom:16px}
input{width:100%;padding:10px 11px;border:1px solid #d0d8df;border-radius:8px;
font-size:1rem;margin-bottom:10px}button{padding:10px 13px;border:0;border-radius:8px;
background:#1c2833;color:white;cursor:pointer;font-weight:600}
.delete{background:none;color:#ad3232;padding:7px 0;margin-top:9px}
.empty{padding:28px;background:white;border:1px solid #e2e7eb;border-radius:14px}
.tag{display:inline-block;background:#eaf2ff;color:#335ca5;border-radius:99px;
padding:5px 11px;font-size:.8rem;font-weight:600}
"""


class DashboardHandler(BaseHTTPRequestHandler):
    server: "DashboardServer"

    def respond(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; img-src 'self'; form-action 'self'")
        self.send_header("Referrer-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/":
            with_db = FaceDB(self.server.db_path)
            try:
                profiles = with_db.list_profiles()
            finally:
                with_db.close()
            cards = []
            for item in profiles:
                pid = int(item["id"])
                name = html.escape(item["name"] or f"Unknown #{pid}")
                current_value = html.escape(item["name"] or "", quote=True)
                token = html.escape(self.server.token, quote=True)
                cards.append(f"""
                  <article class="card">
                    <img src="/photo/{pid}" alt="Saved face preview for profile {pid}">
                    <div class="details">
                      <div class="name">{name}</div>
                      <div class="sub">Profile #{pid} · {item['samples']} samples</div>
                      <form action="/name" method="POST">
                        <input type="hidden" name="token" value="{token}">
                        <input type="hidden" name="id" value="{pid}">
                        <input aria-label="Name for profile {pid}" name="name"
                          value="{current_value}" placeholder="Enter a name" maxlength="80" required>
                        <button type="submit">Save name</button>
                      </form>
                      <form action="/delete" method="POST">
                        <input type="hidden" name="token" value="{token}">
                        <input type="hidden" name="id" value="{pid}">
                        <button class="delete" type="submit">Delete profile</button>
                      </form>
                    </div>
                  </article>""")
            content = ("<div class='grid'>" + "".join(cards) + "</div>") if cards else (
                "<div class='empty'>No profiles yet. Start the camera and show it a face "
                "for about a second to enroll it.</div>"
            )
            page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
            <meta name="viewport" content="width=device-width,initial-scale=1">
            <title>Face Memory — Profiles</title><style>{DASHBOARD_CSS}</style></head>
            <body><span class="tag">Local only</span><h1>Face Memory</h1>
            <p>People your camera has seen. Add a name and future matches will use it.
            The photos and face embeddings stay on this computer. Refresh to see newly
            enrolled people.</p>{content}</body></html>"""
            self.respond(page.encode("utf-8"), "text/html; charset=utf-8")
        elif path.startswith("/photo/"):
            try:
                pid = int(path[len("/photo/"):])
                if pid <= 0:
                    raise ValueError()
            except ValueError:
                self.send_error(404)
                return
            db = FaceDB(self.server.db_path)
            try:
                image_path = db.photo_path(pid) if db.get_profile(pid) else None
                if image_path is None or not image_path.is_file():
                    self.send_error(404)
                    return
                self.respond(image_path.read_bytes(), "image/jpeg")
            finally:
                db.close()
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path not in ("/name", "/delete"):
            self.send_error(404)
            return
        origin = self.headers.get("Origin")
        expected_origin = f"http://127.0.0.1:{self.server.server_port}"
        if origin and origin != expected_origin:
            self.send_error(403, "Unexpected origin")
            return
        try:
            nbytes = int(self.headers.get("Content-Length", "0"))
            if not 0 < nbytes < 8192:
                raise ValueError("Invalid request size")
            data = parse_qs(self.rfile.read(nbytes).decode("utf-8"))
            token = data.get("token", [""])[0]
            if not hmac.compare_digest(token, self.server.token):
                self.send_error(403, "Invalid form token")
                return
            pid = int(data.get("id", [""])[0])
            if pid <= 0:
                raise ValueError("Invalid ID")
            db = FaceDB(self.server.db_path)
            try:
                if path == "/name":
                    updated = db.set_name(pid, data.get("name", [""])[0])
                else:
                    updated = db.delete(pid)
            finally:
                db.close()
            if not updated:
                self.send_error(404, "Profile not found")
                return
        except (ValueError, UnicodeDecodeError) as exc:
            self.send_error(400, str(exc))
            return
        self.send_response(303)
        self.send_header("Location", "/")
        self.send_header("Content-Length", "0")
        self.end_headers()


class DashboardServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], db_path: Path):
        super().__init__(address, DashboardHandler)
        self.db_path = db_path
        self.token = secrets.token_urlsafe(32)


def run_dashboard(port: int = 8765) -> None:
    server = DashboardServer(("127.0.0.1", port), DB_PATH)
    url = f"http://127.0.0.1:{port}"
    print(f"Profile manager running at {url} (Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Local webcam face memory")
    sub = parser.add_subparsers(dest="command")
    camera_parser = sub.add_parser("camera", help="Run live recognition (default)")
    camera_parser.add_argument("--camera-index", type=int, default=0)
    camera_parser.add_argument("--threshold", type=float, default=0.45,
                               help="Minimum cosine similarity for saved profiles (default 0.45)")
    camera_parser.add_argument("--candidate-threshold", type=float, default=0.43,
                               help="Unknown-candidate grouping similarity (default 0.43)")
    manage_parser = sub.add_parser("manage", help="Open local profile manager")
    manage_parser.add_argument("--port", type=int, default=8765)
    sub.add_parser("list", help="List profiles in terminal")
    name_parser = sub.add_parser("name", help="Name profile by ID")
    name_parser.add_argument("id", type=int)
    name_parser.add_argument("name", nargs="+", help="Name to give the profile")
    delete_parser = sub.add_parser("delete", help="Delete profile by ID")
    delete_parser.add_argument("id", type=int)
    args = parser.parse_args()

    if args.command in (None, "camera"):
        if args.command is None:
            args.camera_index, args.threshold, args.candidate_threshold = 0, 0.45, 0.43
        if not (0 <= args.threshold <= 1 and 0 <= args.candidate_threshold <= 1):
            parser.error("Similarity thresholds must be between 0 and 1")
        run_camera(args)
    elif args.command == "manage":
        run_dashboard(args.port)
    else:
        db = FaceDB()
        try:
            if args.command == "list":
                profiles = db.list_profiles()
                if not profiles:
                    print("No profiles yet. Run: python face_memory.py camera")
                for row in profiles:
                    print(f"#{row['id']:<4} {row['name'] or 'Unknown':<25} "
                          f"({row['samples']} samples)")
            elif args.command == "name":
                if not db.set_name(args.id, " ".join(args.name)):
                    parser.error(f"Unknown profile ID {args.id}")
                print(f"Profile #{args.id} named {' '.join(args.name)}")
            elif args.command == "delete":
                if not db.delete(args.id):
                    parser.error(f"Unknown profile ID {args.id}")
                print(f"Deleted profile #{args.id}")
        finally:
            db.close()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
