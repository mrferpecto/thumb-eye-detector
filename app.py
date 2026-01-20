import streamlit as st
import cv2
import numpy as np
from PIL import Image
import mediapipe as mp
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
import av

# Page config
st.set_page_config(page_title="Thumbnail Eye Tracker", layout="wide")

# Initialize session state
if 'heatmap_data' not in st.session_state:
    st.session_state.heatmap_data = None
if 'thumbnail_size' not in st.session_state:
    st.session_state.thumbnail_size = None
if 'gaze_points' not in st.session_state:
    st.session_state.gaze_points = []

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

class VideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.heatmap = None
        self.thumbnail = None
        
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        h, w = img.shape[:2]
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Get eye landmarks (simplified gaze estimation)
                # Left eye: landmarks 33, 133, 160, 159, 158, 144, 145, 153
                # Right eye: landmarks 263, 362, 387, 386, 385, 373, 374, 380
                
                left_eye = face_landmarks.landmark[468]  # Left iris center
                right_eye = face_landmarks.landmark[473]  # Right iris center
                
                # Calculate gaze point (center between irises, projected)
                gaze_x = int((left_eye.x + right_eye.x) / 2 * w)
                gaze_y = int((left_eye.y + right_eye.y) / 2 * h)
                
                # Map to thumbnail coordinates if thumbnail exists
                if st.session_state.thumbnail_size:
                    thumb_w, thumb_h = st.session_state.thumbnail_size
                    # Normalize and map to thumbnail
                    norm_x = gaze_x / w
                    norm_y = gaze_y / h
                    thumb_x = int(norm_x * thumb_w)
                    thumb_y = int(norm_y * thumb_h)
                    
                    # Store gaze point
                    st.session_state.gaze_points.append((thumb_x, thumb_y))
                    
                    # Keep only last 100 points for performance
                    if len(st.session_state.gaze_points) > 100:
                        st.session_state.gaze_points.pop(0)
                
                # Draw gaze point on video feed
                cv2.circle(img, (gaze_x, gaze_y), 10, (0, 255, 0), -1)
                
                # Draw eye landmarks
                for idx in [468, 473]:  # Iris centers
                    landmark = face_landmarks.landmark[idx]
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    cv2.circle(img, (x, y), 3, (255, 0, 0), -1)
        
        return av.VideoFrame.from_ndarray(img, format="bgr24")

def generate_heatmap(thumbnail, gaze_points):
    """Generate heatmap overlay on thumbnail"""
    if not gaze_points:
        return thumbnail
    
    # Create heatmap
    heatmap = np.zeros((thumbnail.shape[0], thumbnail.shape[1]), dtype=np.float32)
    
    # Add Gaussian blur around each gaze point
    for x, y in gaze_points:
        if 0 <= x < thumbnail.shape[1] and 0 <= y < thumbnail.shape[0]:
            cv2.circle(heatmap, (x, y), 50, 1.0, -1)
    
    # Apply Gaussian blur
    heatmap = cv2.GaussianBlur(heatmap, (99, 99), 0)
    
    # Normalize heatmap
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    
    # Apply colormap
    heatmap_colored = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    
    # Blend with original thumbnail
    overlay = cv2.addWeighted(thumbnail, 0.6, heatmap_colored, 0.4, 0)
    
    return overlay

# Title
st.title("🎯 YouTube Thumbnail Eye Tracking Heatmap")
st.markdown("Upload a thumbnail, start your webcam, and see where you're looking in real-time!")

# Sidebar
with st.sidebar:
    st.header("⚙️ Controls")
    
    # Upload thumbnail
    uploaded_file = st.file_uploader("Upload YouTube Thumbnail", type=['png', 'jpg', 'jpeg'])
    
    if uploaded_file:
        thumbnail_img = Image.open(uploaded_file)
        thumbnail_array = np.array(thumbnail_img)
        st.session_state.thumbnail_size = (thumbnail_img.width, thumbnail_img.height)
        
        st.image(thumbnail_img, caption="Original Thumbnail", use_container_width=True)
    
    st.divider()
    
    if st.button("🔄 Reset Heatmap"):
        st.session_state.gaze_points = []
        st.rerun()
    
    st.divider()
    st.markdown("### 📊 Stats")
    st.metric("Gaze Points Collected", len(st.session_state.gaze_points))

# Main content
col1, col2 = st.columns(2)

with col1:
    st.subheader("📹 Webcam Feed")
    st.markdown("*Look at the thumbnail while your webcam tracks your eyes*")
    
    # WebRTC configuration
    rtc_configuration = RTCConfiguration(
        {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
    )
    
    webrtc_streamer(
        key="eye-tracking",
        video_processor_factory=VideoProcessor,
        rtc_configuration=rtc_configuration,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

with col2:
    st.subheader("🔥 Heatmap Overlay")
    st.markdown("*Real-time visualization of where you're looking*")
    
    if uploaded_file and st.session_state.gaze_points:
        # Generate and display heatmap
        thumbnail_with_heatmap = generate_heatmap(
            cv2.cvtColor(thumbnail_array, cv2.COLOR_RGB2BGR),
            st.session_state.gaze_points
        )
        st.image(
            cv2.cvtColor(thumbnail_with_heatmap, cv2.COLOR_BGR2RGB),
            caption="Heatmap (updates every few seconds)",
            use_container_width=True
        )
        
        # Auto-refresh for heatmap updates
        st.empty()
        
    elif uploaded_file:
        st.info("👁️ Start looking at the thumbnail! The heatmap will appear as eye tracking data is collected.")
    else:
        st.warning("⬅️ Upload a thumbnail to get started!")

# Footer
st.divider()
st.markdown("""
### 💡 How it works:
1. **Upload** a YouTube thumbnail image
2. **Allow** webcam access when prompted
3. **Look** at different parts of the thumbnail
4. **Watch** the heatmap build up showing where your eyes focus!

*Note: Eye tracking uses facial landmarks. Works best with good lighting and looking directly at the screen.*
""")
