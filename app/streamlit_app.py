"""Run:
1) Start API: py -3.13 -m uvicorn src.api:app --host 127.0.0.1 --port 8000
2) Start UI:  streamlit run app/streamlit_app.py

For webcam mode install:
pip install streamlit-webrtc av opencv-python
"""
import os
import time
import threading

import requests
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Fresh vs Rotten", page_icon="🍎", layout="centered")
st.title("🍎 Fresh vs Rotten Produce")
st.caption("Classify fruit images or use your webcam for live predictions.")

api = os.getenv("FRESH_ROTTEN_API", "http://127.0.0.1:8000")

# Check API and available trained checkpoints.
try:
    response = requests.get(api + "/models", timeout=3)
    response.raise_for_status()
    info = response.json()
    trained = [model for model, is_trained in info["trained"].items() if is_trained]
except Exception as exc:
    trained = []
    st.error(f"API is not reachable. Start it with: uvicorn src.api:app --reload\n\nDetails: {exc}")

if trained:
    selected = st.selectbox("Model", trained)
    mode = st.radio("Input mode", ["Upload Image", "Live Webcam"], horizontal=True)

    if mode == "Upload Image":
        upload = st.file_uploader(
            "Choose a fruit image",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )
        if upload:
            st.image(upload, caption="Uploaded image", use_container_width=True)
            if st.button("Classify", type="primary"):
                with st.spinner("Analyzing image..."):
                    try:
                        result_response = requests.post(
                            api + "/predict",
                            params={"model_name": selected},
                            files={
                                "file": (
                                    upload.name,
                                    upload.getvalue(),
                                    upload.type or "application/octet-stream",
                                )
                            },
                            timeout=120,
                        )
                        result_response.raise_for_status()
                        result = result_response.json()

                        st.success(f"Prediction: **{result['prediction']}**")
                        st.metric("Confidence", f"{result['confidence']:.2%}")
                        st.subheader("Top 3 predictions")
                        for item in result["top3"]:
                            st.write(f"{item['class']} — {item['confidence']:.2%}")
                            st.progress(float(item["confidence"]))
                    except Exception as exc:
                        st.error(f"Prediction failed: {exc}")

    else:
        st.info(
            "Allow camera access when your browser asks. "
            "The app sends a frame for prediction about once per second."
        )
        st.caption(
            "Webcam access normally requires localhost or HTTPS. "
            "Keep the FastAPI server running while using this mode."
        )

        try:
            import av
            import cv2
            from streamlit_webrtc import webrtc_streamer, WebRtcMode
        except ImportError:
            st.error(
                "Webcam dependencies are missing. Run:\n\n"
                "`pip install streamlit-webrtc av opencv-python`"
            )
        else:
            class FruitVideoProcessor:
                def __init__(self):
                    self.last_request = 0.0
                    self.last_prediction = "Waiting for frame..."
                    self.last_confidence = None
                    self.lock = threading.Lock()

                def recv(self, frame):
                    image = frame.to_ndarray(format="bgr24")
                    now = time.monotonic()

                    # Limit API calls to approximately one per second.
                    if now - self.last_request >= 1.0:
                        self.last_request = now
                        try:
                            ok, encoded = cv2.imencode(".jpg", image)
                            if not ok:
                                raise RuntimeError("Could not encode webcam frame.")

                            result_response = requests.post(
                                api + "/predict",
                                params={"model_name": selected},
                                files={
                                    "file": (
                                        "webcam.jpg",
                                        encoded.tobytes(),
                                        "image/jpeg",
                                    )
                                },
                                timeout=15,
                            )
                            result_response.raise_for_status()
                            result = result_response.json()
                            prediction = result.get("prediction", "Unknown")
                            confidence = float(result.get("confidence", 0.0))
                            with self.lock:
                                self.last_prediction = prediction
                                self.last_confidence = confidence
                        except Exception as exc:
                            with self.lock:
                                self.last_prediction = f"API error: {exc}"
                                self.last_confidence = None

                    with self.lock:
                        label = self.last_prediction
                        confidence = self.last_confidence

                    if confidence is None:
                        overlay = label
                    else:
                        overlay = f"{label} ({confidence:.1%})"

                    cv2.rectangle(image, (8, 8), (image.shape[1] - 8, 54), (0, 0, 0), -1)
                    cv2.putText(
                        image,
                        overlay[:90],
                        (18, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    return av.VideoFrame.from_ndarray(image, format="bgr24")

            webrtc_streamer(
                key="fresh-rotten-live-camera",
                mode=WebRtcMode.SENDRECV,
                video_processor_factory=FruitVideoProcessor,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )

elif not st.session_state.get("api_error_shown"):
    st.info("No trained checkpoints found yet. Train the model notebooks, then restart the API.")