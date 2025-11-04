from diffusers import StableDiffusionXLPipeline
import torch

# Load SDXL model
pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0"
).to("cpu")

# Generate an image
prompt = "A futuristic city skyline at sunset, cinematic style"
image = pipe(prompt).images[0]

# Save result
image.save("sdxl_city.png")
