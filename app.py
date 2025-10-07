import os
import base64
from fastapi import FastAPI, File, UploadFile, HTTPException
import uvicorn
from src.workflow.disease_workflow import CropDiseaseWorkflow
from src.schemas.schemas import ClassificationResponse
from src.config.settings import settings


# Configuration
OPENAI_API_KEY = settings.openai_api_key
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY environment variable is required")

# Initialize FastAPI app
app = FastAPI(
    title="Crop Disease Classification API",
    description="AI-powered crop and plant disease classification",
    version="1.0.0"
)

# Global workflow instance
workflow = CropDiseaseWorkflow(OPENAI_API_KEY)


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Crop Disease Classification API",
        "endpoints": {
            "classify": "/classify",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/classify", response_model=ClassificationResponse)
async def classify_image(file: UploadFile = File(...)):
    """
    Classify disease in an uploaded image.

    Args:
        file: Image file (PNG, JPG, JPEG)

    Returns:
        ClassificationResponse with disease classification results
    """
    
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")

    allowed_types = ['image/jpeg', 'image/jpg', 'image/png']
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image type. Allowed: {allowed_types}"
        )

    try:
        
        image_data = await file.read()

        # Validate image size (max 10MB)
        if len(image_data) > 10 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Image too large. Max 10MB")

        # Convert to base64
        image_base64 = base64.b64encode(image_data).decode('utf-8')

        # Determine image format
        image_format = file.content_type.split('/')[-1]
        if image_format == 'jpeg':
            image_format = 'jpg'

        # Run workflow
        result = workflow.run_workflow(image_base64, image_format)

        # Build response
        response = _build_response(result)
        return response

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")


def _build_response(workflow_result: dict) -> ClassificationResponse:
    """Build API response from workflow results."""
    validation = workflow_result.get("validation")
    error_message = workflow_result.get("error_message")

    if error_message and validation == "reject":
        # Image rejected
        return ClassificationResponse(
            status="rejected",
            validation=validation,
            validation_reason=workflow_result.get("validation_reason"),
            error_message=error_message
        )
    elif error_message:
        # Other error
        return ClassificationResponse(
            status="error",
            error_message=error_message
        )
    elif validation == "accept":
        # Successful classification
        return ClassificationResponse(
            status="success",
            validation=validation,
            validation_reason=workflow_result.get("validation_reason"),
            classified_disease=workflow_result.get("classified_disease"),
            description=workflow_result.get("description"),
            cure=workflow_result.get("cure"),
            confidence_score=workflow_result.get("confidence_score")
        )
    else:
        # Unexpected state
        return ClassificationResponse(
            status="error",
            error_message="Unexpected workflow state"
        )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)