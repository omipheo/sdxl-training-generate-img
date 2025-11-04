from diffusers import StableDiffusionXLPipeline
import torch

# Check if CUDA is available
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load SDXL model with memory-efficient settings
try:
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        dtype=torch.float16 if device == "cuda" else torch.float16,
        low_cpu_mem_usage=True,
        use_safetensors=True
    )
    
    # Enable memory efficient attention if available
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    
    pipe = pipe.to(device)
    print("Model loaded successfully!")
    
    # Generate an image
    prompt = "A futuristic city with skyline at sunset, cinematic style"
    print(f"Generating image with prompt: {prompt}")
    image = pipe(prompt, num_inference_steps=30).images[0]
    
    # Save result
    image.save("sdxl_city.png")
    print("Image saved as sdxl_city.png")
    
except Exception as e:
    print(f"Error occurred: {e}")
    import traceback
    traceback.print_exc()