# 🌱 Crop Disease Classification API

A farmer-friendly AI-powered crop and plant disease classification system using generative AI approach and FastAPI backend. Designed to provide simple, easy-to-understand disease descriptions and treatment recommendations for farmers.

## 🚀 Features

- **Smart Image Validation**: Automatically checks if images contain plants/crops
- **Disease Classification**: Uses GPT-4o to accurately identify plant diseases
- **Farmer-Friendly Language**: Provides descriptions and treatments in simple, easy-to-understand language
- **Treatment Recommendations**: Offers practical, actionable advice for farmers
- **REST API**: Clean and simple endpoint for image classification
- **Structured Workflow**: Uses LangGraph for reliable, step-by-step processing

## 📋 Requirements

- Python 3.8+
- OpenAI API key
- Conda environment (recommended)

## 🛠️ Installation

1. **Create conda environment (recommended)**
   ```bash
   conda create -n langgraph python=3.11
   conda activate langgraph
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   Create a `.env` file in the project root:
   ```env
   OPENAI_API_KEY=your-openai-api-key-here
   OPENAI_MODEL=gpt-4o
   ```

## 🏃‍♂️ Running the Application

```bash
python app.py
```

The API will be available at:
- **API**: http://localhost:8000
- **Interactive Docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 📡 API Usage

### POST /classify
Upload an image for plant disease classification.

**Request:**
- `file`: Image file (PNG, JPG, JPEG, max 10MB)

**Response:**
```json
{
  "status": "success|rejected|error",
  "validation": "accept|reject",
  "validation_reason": "Reason for validation decision",
  "classification_result": "Disease name or health status",
  "detailed_description": "Simple description of the disease",
  "treatment_recommendations": "Easy-to-follow treatment advice",
  "confidence_score": 0.85,
  "error_message": null
}
```

### Example with curl:
```bash
curl -X POST "http://localhost:8000/classify" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@plant_image.jpg"
```

### Example with Python requests:
```python
import requests

url = "http://localhost:8000/classify"
files = {"file": open("plant_image.jpg", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

## 🔄 Workflow Architecture

The system uses LangGraph StateGraph with this processing flow:

1. **Image Validation** → Validates if the image contains plant/crop content
2. **Disease Classification** → Identifies specific diseases or health conditions
3. **Description Generation** → Creates farmer-friendly disease descriptions
4. **Treatment Generation** → Provides practical treatment recommendations

**Conditional Routing**: If validation fails, the workflow stops and returns a rejection message.

## 📁 Project Structure

```
crop disease/
├── app.py                      # FastAPI application entry point
├── src/
│   ├── workflow/
│   │   └── disease_workflow.py # LangGraph workflow implementation
│   ├── schemas/
│   │   └── schemas.py          # Pydantic models for structured output
│   └── config/
│       └── settings.py         # Configuration management
├── requirements.txt            # Exact dependency versions
├── .env                       # Environment variables
└── README.md                  # Project documentation
```

## � Technical Details

### Dependencies
- **FastAPI 0.115.6**: Modern web framework for APIs
- **LangGraph 0.2.56**: State machine workflow management
- **LangChain 0.3.9**: LLM integration and chaining
- **OpenAI 1.55.3**: GPT-4 Vision API access
- **Pydantic 2.10.3**: Data validation and structured output
- **Uvicorn 0.32.1**: ASGI server

### Key Features
- **Structured Output**: Uses Pydantic models for reliable data validation
- **State Management**: LangGraph handles complex workflow states
- **Error Handling**: Comprehensive error management throughout the pipeline
- **Farmer-Focused**: All outputs optimized for non-technical users

## 🌾 For Farmers

This system is designed specifically for farmers and agricultural workers:

- **Simple Language**: All disease descriptions use everyday words
- **Practical Advice**: Treatment recommendations focus on actionable steps
- **Common Materials**: Suggests easily available household or farm materials
- **Clear Instructions**: Step-by-step guidance for disease treatment
- **Prevention Tips**: Advice on avoiding future problems

## �🐛 Troubleshooting

### Common Issues:
- **API Key Error**: 
  - Ensure `OPENAI_API_KEY` is set in `.env` file
  - Verify you have GPT-4 Vision access
- **Image Rejected**: 
  - Upload clear images of plants, crops, or leaves
  - Ensure image shows plant-related content
- **Import Errors**: 
  - Install all requirements: `pip install -r requirements.txt`
  - Use conda environment: `conda activate langgraph`
- **Port Already in Use**:
  - Change port in `app.py`: `uvicorn.run(app, host="0.0.0.0", port=8001)`

### Getting Help:
1. Check the interactive API docs at `/docs`
2. Verify all environment variables are set
3. Ensure image file size is under 10MB
4. Test with sample plant images first

## 📝 Usage Notes

- **Supported Image Formats**: PNG, JPG, JPEG
- **Maximum File Size**: 10MB
- **API Rate Limits**: Depends on your OpenAI plan
- **Best Results**: Use clear, well-lit images of affected plant parts
- **Language**: All responses optimized for farmer accessibility

