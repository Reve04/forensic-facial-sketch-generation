import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
import cv2
import numpy as np
from PIL import Image
import gradio as gr
from deepface import DeepFace
import os
import random

# --- 1. SETUP: MAX ACCURACY PIPELINE ---
# Create database structure if missing
if not os.path.exists("face_db"):
    os.makedirs("face_db")
    for gender in ["male", "female"]:
        path = os.path.join("face_db", gender)
        if not os.path.exists(path): os.makedirs(path)

print("⏳ Loading Facial Sketch Generator...")
model_id = "SG161222/Realistic_Vision_V5.1_noVAE"

# Main Text-to-Image Pipe (High Quality Scheduler)
pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config, 
    use_karras_sigmas=True, 
    algorithm_type="sde-dpmsolver++"
)
pipe.enable_attention_slicing()

device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = pipe.to(device)

print(f"✅ Facial Sketch Generator Ready on {device}")

# --- 2. SKETCH LOGIC ---
def photo_to_sketch(image):
    open_cv_image = np.array(image)
    gray_image = cv2.cvtColor(open_cv_image, cv2.COLOR_RGB2GRAY)
    inverted_image = 255 - gray_image
    blurred_image = cv2.GaussianBlur(inverted_image, (21, 21), 0)
    inverted_blurred = 255 - blurred_image
    sketch = cv2.divide(gray_image, inverted_blurred, scale=256.0)
    return Image.fromarray(sketch)

# --- 3. GENERATION FUNCTIONS (HIGH FIDELITY) ---

def run_stable_diffusion(prompt, seed=None):
    generator = torch.Generator(device=device).manual_seed(int(seed)) if seed else None
    
    # Strict Forensic Prompting
    enhanced_prompt = (
        f"mugshot of a {prompt}, front view, looking directly at camera, "
        "symmetrical face, neutral expression, 8k, highly detailed texture, "
        "forensic photography, sharp focus, hyperrealistic, pore details"
    )
    
    negative_prompt = (
        "smiling, side view, looking away, tilted head, cartoon, 3d, painting, "
        "anime, disfigured, bad anatomy, glasses, makeup, jewelry, messy, "
        "blur, out of focus, low resolution"
    )
    
    # 35 Steps = Max Quality
    image = pipe(
        enhanced_prompt, 
        negative_prompt=negative_prompt, 
        height=512, 
        width=512, 
        num_inference_steps=35, 
        guidance_scale=7.5,
        generator=generator
    ).images[0]
    return image

# Wrappers
def generate_suspect_logic(prompt):
    photo = run_stable_diffusion(prompt)
    sketch = photo_to_sketch(photo)
    return photo, sketch

def generate_multiple_logic(prompt, num_images):
    diversity_traits = [
        "pale fair skin", "olive mediterranean skin", 
        "dark brown skin", "medium tan skin"
    ]
    gallery = []
    print(f"Generating {num_images} variations...")
    for i in range(int(num_images)):
        trait = diversity_traits[i % len(diversity_traits)]
        seed = random.randint(0, 999999)
        # Weighting traits to force diversity
        photo = run_stable_diffusion(f"({trait}:1.4), {prompt}, distinct structure", seed=seed)
        gallery.append(photo_to_sketch(photo))
    return gallery

def generate_composite_face(gender, age, face_shape, eyes, nose, mouth, hair):
    # High weights to force dropdown selection compliance
    desc = (
        f"{age} {gender}, {face_shape} face shape, "
        f"({eyes} eyes:1.5), ({nose} nose:1.5), ({mouth} mouth:1.4), "
        f"{hair} hair style"
    )
    print(f"🔨 Building: {desc}")
    photo = run_stable_diffusion(desc)
    sketch = photo_to_sketch(photo)
    return photo, sketch

# --- 4. DATABASE SEARCH (ARCFACE INTEGRATION) ---
def search_database(input_image, gender_filter):
    print(f"🚀 Scanning Database with ArcFace (Filter: {gender_filter})...")
    temp_path = "temp_search.jpg"
    input_image.save(temp_path)
    
    base_db = "face_db"
    target_files = []
    valid_exts = ('.jpg', '.jpeg', '.png')

    if gender_filter == "All":
        for root, _, files in os.walk(base_db):
            for file in files:
                if file.lower().endswith(valid_exts): target_files.append(os.path.join(root, file))
    
    elif gender_filter in ["Male", "Female"]:
        path = os.path.join(base_db, gender_filter.lower())
        if os.path.exists(path):
            target_files = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(valid_exts)]

    if not target_files: return [], "❌ No images found in selected folder."

    matches = []
    for file_path in target_files:
        try:
            # FIXED: Changed img2_path=t to file_path and enforced ArcFace + Cosine
            res = DeepFace.verify(
                img1_path=temp_path, 
                img2_path=file_path, 
                model_name="ArcFace", 
                distance_metric="cosine",
                enforce_detection=False
            )
            # Store path, distance score, and true/false verification boolean
            matches.append((file_path, res['distance'], res['verified']))
        except Exception as e: 
            print(f"Error scanning {file_path}: {e}")
            pass

    # Sort by distance (lower is better)
    matches.sort(key=lambda x: x[1])
    top_matches = matches[:4]
    
    found_images = []
    for path, score, is_verified in top_matches:
        img = Image.open(path)
        found_images.append(img)
    
    if found_images:
        best_score = top_matches[0][1]
        is_verified = top_matches[0][2]
        
        # Threshold logic for better reporting
        if is_verified:
            status = f"✅ RELIABLE MATCH FOUND (Score: {best_score:.3f})"
        else:
            status = f"⚠️ LOW CONFIDENCE: Closest match shown (Score: {best_score:.3f})"
            
        return found_images, status
        
    return [], "❌ No matches found."

# --- 5. GRADIO INTERFACE ---
custom_css = """
body { background-color: #0b0f19; }
h1 { color: #b197fc; text-align: center; font-family: sans-serif; }
.gradio-container { background-color: #0b0f19; color: white; }
button.primary { background: linear-gradient(45deg, #7048e8, #b197fc); border: none; font-weight: bold; }
"""

with gr.Blocks(theme=gr.themes.Soft(), css=custom_css) as demo:
    gr.Markdown("# 🕵️ Facial Sketch Generator")
    
    with gr.Tabs():
        # TAB 1: TEXT
        with gr.TabItem("1. Generate Sketch"):
            with gr.Row():
                with gr.Column():
                    t1_input = gr.Textbox(label="Suspect Description", placeholder="e.g. Man with scar on cheek...")
                    t1_btn = gr.Button("Generate", variant="primary")
                with gr.Column():
                    t1_photo = gr.Image(label="Color Ref", type="pil")
                    t1_sketch = gr.Image(label="Sketch", type="pil")
            t1_btn.click(fn=generate_suspect_logic, inputs=t1_input, outputs=[t1_photo, t1_sketch])

        # TAB 2: VARIATIONS
        with gr.TabItem("2. Variations"):
            with gr.Row():
                with gr.Column(scale=1):
                    t2_input = gr.Textbox(label="Description")
                    t2_slider = gr.Slider(2, 4, 3, step=1, label="Count")
                    t2_btn = gr.Button("Generate", variant="primary")
                with gr.Column(scale=2):
                    t2_gallery = gr.Gallery(label="High-Fidelity Results", columns=3)
            t2_btn.click(fn=generate_multiple_logic, inputs=[t2_input, t2_slider], outputs=t2_gallery)

        # TAB 3: DATABASE
        with gr.TabItem("3. Database"):
            gr.Markdown("Select Gender to speed up search.")
            with gr.Row():
                with gr.Column(scale=1):
                    t3_input = gr.Image(label="Input", type="pil")
                    t3_gender = gr.Radio(["All", "Male", "Female"], label="Filter", value="All")
                    t3_btn = gr.Button("Scan", variant="secondary")
                    t3_status = gr.Textbox(label="Status")
                with gr.Column(scale=2):
                    t3_gallery = gr.Gallery(label="Matches")
            t3_btn.click(fn=search_database, inputs=[t3_input, t3_gender], outputs=[t3_gallery, t3_status])
        
        # TAB 4: COMPOSITE
        with gr.TabItem("4. Face Builder"):
            with gr.Row():
                with gr.Column(scale=1):
                    c_gender = gr.Radio(["Male", "Female"], value="Male")
                    c_age = gr.Radio(["Young", "Middle-Aged", "Old"], value="Middle-Aged")
                    c_face = gr.Dropdown(["Oval", "Round", "Square", "Long"], value="Oval")
                    c_eyes = gr.Dropdown(["Almond", "Round", "Narrow"], value="Almond")
                    c_nose = gr.Dropdown(["Straight", "Hooked", "Button"], value="Straight")
                    c_mouth = gr.Dropdown(["Thin Lips", "Full Lips"], value="Thin Lips")
                    c_hair = gr.Dropdown(["Short", "Long", "Bald"], value="Short")
                    c_btn = gr.Button("Build", variant="primary")
                with gr.Column(scale=1):
                    c_photo = gr.Image(label="Composite Color")
                    c_sketch = gr.Image(label="Composite Sketch")
            c_btn.click(fn=generate_composite_face, inputs=[c_gender, c_age, c_face, c_eyes, c_nose, c_mouth, c_hair], outputs=[c_photo, c_sketch])

if __name__ == "__main__":
    demo.launch(inbrowser=True)