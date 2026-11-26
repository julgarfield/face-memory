# Face Memory

Face Memory is a local macOS webcam app that recognizes faces it has seen before. A new face gets a label like `Unknown #1` after repeated sightings. Give the profile a name in the browser dashboard and the camera window will use that name for future matches.

## Get started on macOS

You’ll need Python 3.10 or newer and a webcam. From Terminal, run:

```bash
git clone https://github.com/julgarfield/face-memory.git
cd face-memory
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python face_memory.py camera
```

On its first camera run, the app downloads the YuNet detector and SFace recognizer into `models/`. SFace is about 39 MB. With the camera window focused, press **Q** or **Esc** to quit.

If macOS blocks the camera, allow access for Terminal or your IDE in **System Settings → Privacy & Security → Camera**, then reopen that app. If you have a second camera, try `python face_memory.py camera --camera-index 1`.

### Download the models manually if Python reports an SSL error

Run these commands from the project root. The `-o` paths put both files in `models/`.

```bash
mkdir -p models
curl --fail --location \
  --output models/face_detection_yunet_2023mar.onnx \
  https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl --fail --location \
  --output models/face_recognition_sface_2021dec.onnx \
  https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
```

You can also download the two files from those URLs in your browser and move them into `models/` with the filenames shown above. Run `python face_memory.py camera` again to use the downloaded files.

## Manage profiles

In a second terminal, go to the project root, activate the environment, and start the dashboard:

```bash
source .venv/bin/activate
python face_memory.py manage
```

The manager opens at <http://127.0.0.1:8765>. Use it to view, rename, or delete profiles. Refresh the page to see newly enrolled faces. The camera reloads the profile list about once a second. If port 8765 is busy, use `python face_memory.py manage --port 8766`.

The same operations are available from the terminal. Replace the example IDs with ones listed by the app.

```bash
python face_memory.py list
python face_memory.py name 1 "Alex"
python face_memory.py delete 2
```

## How it works

1. OpenCV runs YuNet on each frame to locate faces and landmarks. SFace aligns each detected face and produces a 128-dimensional embedding.
2. The app compares that embedding with saved samples using cosine similarity. It groups unfamiliar observations in memory and saves one cropped JPEG and several embeddings after at least seven counted sightings over at least 0.7 seconds. Faces smaller than 65 pixels on either side are skipped.
3. SQLite stores profile names and embeddings across sessions. A Python standard-library HTTP server bound to `127.0.0.1` serves the dashboard, which reads and updates the same database as the camera process.

`face_memory.py` contains the camera, matching logic, storage, dashboard, and command-line entry point. `tests/test_core.py` covers matching, enrollment, storage, and the dashboard.

## Privacy and limitations

- Use the app with people who have agreed to be enrolled. Face crops and embeddings are sensitive. Keep `data/` private.
- Profiles and embeddings live in `data/profiles.sqlite3` and its SQLite sidecar files. Thumbnails live in `data/photos/`. Matching runs on your computer. The app saves thumbnails and embeddings and does not record full video or upload profiles.
- To reset profiles, close the camera and manager before deleting the local `data/` directory. Deleting a profile in the app removes it from the active database and deletes its thumbnail. A person still in view can be enrolled again.
- Changes in lighting, pose, or face coverings, and similarities between people can cause false matches or duplicate profiles. The camera defaults to a match threshold of `0.45` and an unknown grouping threshold of `0.43`. Run `python face_memory.py camera --help` to see the options. A lower match threshold accepts more matches and increases the chance of false identifications.
- The app has no liveness check. A photo or screen can fool it. Use it as a learning project and keep it out of access control or other high-stakes decisions.

## Tests

From the project root with the virtual environment active, run:

```bash
python -m unittest discover -s tests -v
```

Tests use synthetic embeddings and images in temporary directories. They require the Python dependencies and a local loopback connection. A webcam and model downloads are unnecessary for the suite.

## License and attribution

Face Memory’s source code is available under the [MIT License](LICENSE). The project repository contains source and documentation. Models and library binaries are obtained upstream and carry their own terms.

- **YuNet** by Wei Wu, Hanyang Peng, and Shiqi Yu. The OpenCV Zoo YuNet directory, including the 2023 model used here, is MIT licensed. [Model and paper](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [Upstream license](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE)
- **SFace** contributed to OpenCV Zoo by Yaoyao Zhong, with ONNX conversion credited to Chengrui Wang. The OpenCV Zoo SFace directory, including the 2021 model used here, is Apache 2.0 licensed. [Model and paper](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) · [Upstream license](https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/LICENSE)
- **OpenCV** is Apache 2.0 licensed. The **opencv-python** packaging scripts use MIT and the wheels carry additional third-party notices. [Packaging and licensing](https://github.com/opencv/opencv-python#licensing)
- **NumPy** uses the BSD 3-Clause license. [Upstream license](https://numpy.org/doc/stable/license.html)
