"""
ModelsLab Image Generation Engine for Open WebUI

Supports text-to-image, image-to-image, and image editing via ModelsLab API.
API Docs: https://docs.modelslab.com/
"""

import requests
import logging
from typing import Optional, Dict, Any, List

log = logging.getLogger(__name__)

MODELSLAB_BASE_URL = "https://modelslab.com/api/v6"


async def modelslab_generate_image(
    prompt: str,
    api_key: str,
    negative_prompt: str = "",
    width: int = 1024,
    height: int = 1024,
    samples: int = 1,
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    model_id: str = "flux",
    **kwargs
) -> Dict[str, Any]:
    """
    Generate images using ModelsLab API
    
    Args:
        prompt: Text description of the desired image
        api_key: ModelsLab API key
        negative_prompt: Things to avoid in the image
        width: Image width (256-1024, divisible by 8)
        height: Image height (256-1024, divisible by 8)
        samples: Number of images to generate (1-4)
        num_inference_steps: Inference steps (20-50)
        guidance_scale: Guidance scale (1-20)
        model_id: Model to use (flux, stable-diffusion, etc.)
    
    Returns:
        Dict with status and image URLs
    """
    url = f"{MODELSLAB_BASE_URL}/images/text2img"
    
    payload = {
        "key": api_key,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "samples": samples,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "model_id": model_id,
        **kwargs
    }
    
    try:
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
        result = response.json()
        
        if result.get("status") == "success":
            return {
                "status": "success",
                "images": result.get("output", []),
                "generationTime": result.get("generationTime", 0)
            }
        elif result.get("status") == "processing":
            # Async generation - return the request ID for polling
            return {
                "status": "processing",
                "id": result.get("id"),
                "message": "Image generation started. Poll for results."
            }
        else:
            return {
                "status": "error",
                "message": result.get("message", "Unknown error")
            }
    except requests.exceptions.RequestException as e:
        log.error(f"ModelsLab API error: {e}")
        return {
            "status": "error",
            "message": str(e)
        }


async def modelslab_fetch_image(request_id: str, api_key: str) -> Dict[str, Any]:
    """
    Fetch async image generation result
    
    Args:
        request_id: The ID returned from async generation
        api_key: ModelsLab API key
    
    Returns:
        Dict with status and image URLs
    """
    url = f"{MODELSLAB_BASE_URL}/images/fetch/{request_id}"
    
    payload = {"key": api_key}
    
    try:
        response = requests.post(url, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        
        if result.get("status") == "success":
            return {
                "status": "success",
                "images": result.get("output", []),
                "generationTime": result.get("generationTime", 0)
            }
        elif result.get("status") == "processing":
            return {
                "status": "processing",
                "message": "Still processing..."
            }
        else:
            return {
                "status": "error",
                "message": result.get("message", "Unknown error")
            }
    except requests.exceptions.RequestException as e:
        log.error(f"ModelsLab fetch error: {e}")
        return {
            "status": "error",
            "message": str(e)
        }
