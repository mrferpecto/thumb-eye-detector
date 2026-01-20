import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
from PIL import Image

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(layout="wide", page_title="Thumbnail Vision AI")

st.title("👁️ Thumbnail Vision: AI vs Human")
st.markdown("**Compara cómo ve tu miniatura un algoritmo vs. un humano real.**")

# --- ESTADO COMPARTIDO (Para pasar la imagen entre pestañas) ---
if "uploaded_image_rgb" not in st.session_state:
    st.session_state.uploaded_image_rgb = None

# --- FUNCIÓN DE SALIENCIA MANUAL (Sin librerías extrañas) ---
def get_saliency_map(img_bgr):
    # 1. Convertir a escala de grises
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # 2. Spectral Residual (Implementación manual con NumPy)
    # Transformada de Fourier
    dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    
    # Amplitud (Log Spectrum)
    magnitude_spectrum = 20 * np.log(cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1]))
    
    # Filtro de media (Local Average)
    check_size = 3
    avg_spectrum = cv2.blur(magnitude_spectrum, (check_size, check_size))
    
    # Spectral Residual
    spectralResidual = magnitude_spectrum - avg_spectrum
    
    # Transformada Inversa
    dft_shift[:, :, 0] = np.exp(spectralResidual) * np.cos(np.angle(dft_shift[:, :, 0] + 1j*dft_shift[:, :, 1]))
    dft_shift[:, :, 1] = np.exp(spectralResidual) * np.sin(np.angle(dft_shift[:, :, 0] + 1j*dft_shift[:, :, 1]))
    
    back_ishift = np.fft.ifftshift(dft_shift)
    img_back = cv2.idft(back_ishift)
    img_back = cv2.magnitude(img_back[:, :, 0], img_back[:, :, 1])
    
    # 3. Suavizar resultado
    cv2.normalize(img_back, img_back, 0, 1, cv2.NORM_MINMAX)
    img_back = cv2.GaussianBlur(img_back, (9, 9), 0)
    
    return img_back

# --- PESTAÑAS ---
tab_ai, tab_human = st.tabs(["🤖 Predicción IA", "👀 Rastreo Ocular Humano"])

# ==========================================
# PESTAÑA 1: IA (Saliencia)
# ==========================================
with tab_ai:
    st.header("Análisis de IA")
    uploaded_file = st.file_uploader("Sube tu miniatura (JPG/PNG)", type=['jpg', 'png', 'jpeg'])

    if uploaded_file:
        # Cargar imagen
        image_pil = Image.open(uploaded_file).convert('RGB')
        image_np = np.array(image_pil)
        st.session_state.uploaded_image_rgb = image_np # Guardar para la otra pestaña
        
        # Procesar
        img_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        
        try:
            # Usamos nuestra función manual blindada
            saliency_map = get_saliency_map(img_bgr)
            
            # Colorear mapa
            heatmap = cv2.applyColorMap((saliency_map * 255).astype("uint8"), cv2.COLORMAP_JET)
            overlay = cv2.addWeighted(img_bgr, 0.6, heatmap, 0.4, 0)
            
            # Mostrar
            c1, c2 = st.columns(2)
            c1.image(image_pil, caption="Original", use_container_width=True)
            c2.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="Mapa de Calor IA", use_container_width=True)
            
        except Exception as e:
            st.error(f"Error procesando la imagen: {e}")

# ==========================================
# PESTAÑA 2: HUMANO (Webcam)
# ==========================================
with tab_human:
    st.header("Rastreo Ocular en Tiempo Real")
    
    if st.session_state.uploaded_image_rgb is None:
        st.warning("⚠️ Primero sube una imagen en la pestaña anterior.")
    else:
        st.info("Dale a 'START', permite la cámara y mira a la IZQUIERDA, CENTRO o DERECHA de tu pantalla.")

        # Inicializar MediaPipe
        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        class HeatmapProcessor(VideoTransformerBase):
            def __init__(self):
                self.target_rgb = st.session_state.uploaded_image_rgb
                self.h, self.w, _ = self.target_rgb.shape
                self.heat_matrix = np.zeros((self.h, self.w), dtype=np.float32)
                
            def transform(self, frame):
                img_cam = frame.to_ndarray(format="bgr24")
                results = face_mesh.process(cv2.cvtColor(img_cam, cv2.COLOR_BGR2RGB))
                
                status_text = "ESPERANDO ROSTRO..."
                
                if results.multi_face_landmarks:
                    lm = results.multi_face_landmarks[0].landmark
                    
                    # Lógica simple de dirección de mirada (Iris vs Ojo)
                    # Ojo Izquierdo: 362 (Interior), 263 (Exterior), 474 (Iris)
                    dist_total = abs(lm[362].x - lm[263].x)
                    dist_iris = abs(lm[474].x - lm[263].x)
                    
                    ratio = dist_iris / dist_total if dist_total > 0 else 0.5
                    
                    heat_speed = 4.0 
                    
                    if ratio < 0.44:
                        status_text = "<< MIRANDO IZQUIERDA"
                        self.heat_matrix[:, :int(self.w/3)] += heat_speed
                    elif ratio > 0.56:
                        status_text = "MIRANDO DERECHA >>"
                        self.heat_matrix[:, int(self.w*2/3):] += heat_speed
                    else:
                        status_text = "|| CENTRO ||"
                        self.heat_matrix[:, int(self.w/3):int(self.w*2/3)] += heat_speed

                # Visualización del mapa
                max_val = np.max(self.heat_matrix)
                norm_map = (self.heat_matrix * (255.0/max(max_val, 50.0))).astype(np.uint8) if max_val > 0 else self.heat_matrix.astype(np.uint8)
                
                blurred_map = cv2.GaussianBlur(norm_map, (101, 101), 0)
                heatmap_color = cv2.applyColorMap(blurred_map, cv2.COLORMAP_JET)
                
                target_bgr = cv2.cvtColor(self.target_rgb, cv2.COLOR_RGB2BGR)
                final = cv2.addWeighted(target_bgr, 0.7, heatmap_color, 0.3, 0)
                
                cv2.putText(final, status_text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                return final

        webrtc_streamer(key="eye_tracker", video_processor_factory=HeatmapProcessor)
