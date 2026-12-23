# Phi-3 Mini Fine-Tuning with LoRA 🚀

This repository contains code and experiments for fine-tuning the **[Microsoft Phi-3 Mini 4K Instruct](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct)** model using **Parameter-Efficient Fine-Tuning (PEFT)** with **Low-Rank Adaptation (LoRA)**.

The project focuses on instruction tuning a lightweight Large Language Model (LLM) for generating engaging product advertisements using natural language generation.

By combining Hugging Face Transformers, PEFT, and experiment tracking with MLflow, the project explores an efficient approach to adapting pre-trained language models for domain-specific text generation tasks.

## Key features

- **Phi-3 Mini Fine-Tuning** — Fine-tune Microsoft's `Phi-3-mini-4k-instruct` language model for product advertisement generation.
- **Parameter-Efficient Fine-Tuning (PEFT)** — Apply LoRA adapters to fine-tune selected model parameters efficiently.
- **Instruction Tuning** — Train the model using instruction-based datasets for product advertisement generation.
- **Hugging Face Integration** — Use Transformers for model loading, training, and text generation.
- **Dataset Management** — Prepare and manage training datasets using Hugging Face Datasets.
- **Training with Trainer** — Use the Hugging Face `Trainer` API for model fine-tuning.
- **Experiment Tracking** — Monitor training experiments, metrics, and artifacts using MLflow.
- **Model Export** — Save fine-tuned models and LoRA adapters for subsequent inference.
- **Text Generation** — Generate product advertisement content using Hugging Face `pipeline`.
- **REST API Integration** — Provide an API integration approach using FastAPI for advertisement generation.

## Technology stack

- **Python** — Primary programming language.
- **Microsoft Phi-3 Mini** — Pre-trained language model.
- **PyTorch** — Deep learning framework.
- **Hugging Face Transformers** — Model loading, training, and inference.
- **PEFT** — Parameter-Efficient Fine-Tuning.
- **LoRA** — Low-Rank Adaptation for efficient model fine-tuning.
- **Hugging Face Datasets** — Training dataset preparation and management.
- **Accelerate** — Distributed and accelerated model training support.
- **MLflow** — Experiment tracking and model artifact management.
- **FastAPI** — REST API integration.
- **Jupyter Notebook** — Interactive experimentation and model training.

## Project structure

```text
AI_Advertisement_Generator_-Phi-3-Mini-Fine-Tuning-LoRA-/
│
├── phi3_mini_4_instruct_model_fine_tune.ipynb
│                                      # Main model fine-tuning notebook
│
├── requirements.txt                   # Project dependencies
│
├── models/                            # Fine-tuned models and LoRA adapters
│
└── README.md                          # Project documentation
```

The `models/` directory is used for storing exported fine-tuned models and LoRA adapters when generated during experimentation.

## Quick start (development)

### 1. Clone the repository

```bash
git clone https://github.com/ChanukaWelagedara/AI_Advertisement_Generator_-Phi-3-Mini-Fine-Tuning-LoRA-.git

cd AI_Advertisement_Generator_-Phi-3-Mini-Fine-Tuning-LoRA-
```

### 2. Create and activate a virtual environment

**Windows (PowerShell)**

```powershell
python -m venv .venv

.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### 3. Install dependencies

Install the required Python packages:

```bash
pip install -r requirements.txt
```

Make sure the installed PyTorch version is compatible with your hardware and CUDA configuration.

### 4. Launch Jupyter Notebook

Start the Jupyter Notebook environment:

```bash
jupyter notebook
```

Open the main training notebook:

```text
phi3_mini_4_instruct_model_fine_tune.ipynb
```

## Model fine-tuning

The main training workflow is implemented in:

```text
phi3_mini_4_instruct_model_fine_tune.ipynb
```

The notebook covers the following stages:

1. **Load the pre-trained model**

   Load the Microsoft Phi-3 Mini Instruct model and its corresponding tokenizer using Hugging Face Transformers.

2. **Prepare the dataset**

   Load and preprocess the product advertisement instruction dataset using Hugging Face Datasets.

3. **Configure LoRA adapters**

   Apply Parameter-Efficient Fine-Tuning using PEFT and LoRA to adapt the pre-trained model.

4. **Configure model training**

   Set up the training process using Hugging Face `Trainer` and the required training configurations.

5. **Train the model**

   Fine-tune the model using instruction-based examples for product advertisement generation.

6. **Track experiments**

   Log relevant training metrics and experiment information using MLflow.

7. **Save the fine-tuned model**

   Export the trained model and LoRA adapters for subsequent inference and deployment.

## Model inference

After fine-tuning, the saved LoRA adapter can be loaded together with the original Phi-3 Mini model to generate product advertisement content.

Example:

```python
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    pipeline
)

from peft import PeftModel

# Base model
base_model = "microsoft/Phi-3-mini-4k-instruct"

# Fine-tuned LoRA adapter directory
lora_model = "./models/phi3-product-ads-lora"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    base_model,
    trust_remote_code=True
)

# Load base model
model = AutoModelForCausalLM.from_pretrained(
    base_model,
    trust_remote_code=True
)

# Load fine-tuned LoRA adapter
model = PeftModel.from_pretrained(
    model,
    lora_model
)

# Create text generation pipeline
generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer
)

# Generate product advertisement
prompt = "Write an engaging advertisement for a smartwatch."

result = generator(
    prompt,
    max_new_tokens=100
)

print(result[0]["generated_text"])
```

**Note:** Update the LoRA adapter path to match the directory where your fine-tuned model was saved. Hardware and model-loading configurations may need adjustment depending on available resources.

## REST API integration (FastAPI)

The project also explores integrating the fine-tuned model with a REST API using FastAPI.

A REST API can provide an interface through which external applications send product information and receive generated advertisement content.

### Example API structure

Create an `app.py` file:

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(
    title="Phi-3 Product Advertisement Generator",
    description="REST API for AI-powered product advertisement generation",
    version="1.0.0"
)

class ProductRequest(BaseModel):
    product_name: str
    product_description: str

@app.get("/")
def home():
    return {
        "message": "Phi-3 Product Advertisement Generator API"
    }

@app.post("/generate-ad")
def generate_ad(request: ProductRequest):

    # Connect the fine-tuned text generation pipeline here.
    # Replace this placeholder with the actual inference logic.

    return {
        "product_name": request.product_name,
        "ad_text": f"Generated advertisement for {request.product_name}"
    }
```

### Run the API

Start the FastAPI application using Uvicorn:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Access the interactive API documentation at:

```text
http://127.0.0.1:8000/docs
```

**Note:** The example endpoint provides the API structure. Connect the actual fine-tuned model inference pipeline to generate advertisement content.

## Experiment tracking with MLflow

MLflow is used to track model training experiments and monitor relevant training metrics.

Start the MLflow user interface:

```bash
mlflow ui
```

Open the dashboard in your browser:

```text
http://127.0.0.1:5000
```

The dashboard can be used to inspect logged experiments, training metrics, and associated artifacts when MLflow logging is configured in the training workflow.

## Requirements

The project uses the following technologies and Python libraries:

- Python 3.10+
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- PEFT
- Accelerate
- MLflow
- FastAPI
- Uvicorn
- Jupyter Notebook

Install the project dependencies using:

```bash
pip install -r requirements.txt
```

For model fine-tuning, a suitable GPU with sufficient memory is recommended. Actual hardware requirements depend on model-loading settings, precision, sequence length, and training configuration.

## Development notes

- The main fine-tuning workflow is maintained in `phi3_mini_4_instruct_model_fine_tune.ipynb`.
- The base model is obtained from the Hugging Face model repository.
- LoRA adapters are used to reduce the number of trainable parameters during fine-tuning.
- Training datasets are prepared for instruction-based product advertisement generation.
- MLflow can be used to monitor training experiments and manage logged artifacts.
- Fine-tuned model outputs and adapters can be stored under the `models/` directory.
- Hugging Face Transformers provides the inference pipeline for generating advertisement text.
- FastAPI can be integrated to expose the model through REST endpoints.

## Troubleshooting

- **Missing dependencies:** Run `pip install -r requirements.txt` to install the required packages.
- **PyTorch installation issues:** Verify that the installed PyTorch version supports your Python version and hardware configuration.
- **CUDA errors:** Check GPU availability, CUDA compatibility, and available GPU memory.
- **Model loading errors:** Verify the Hugging Face model identifier and model-loading configuration.
- **Out-of-memory errors:** Adjust batch size, sequence length, precision, or other training parameters.
- **LoRA adapter errors:** Ensure the adapter directory exists and is compatible with the base model.
- **MLflow dashboard issues:** Verify that MLflow is installed and the tracking server is running.
- **FastAPI errors:** Check the application entry point and required dependencies before starting the API.

## License

This project is licensed under the **MIT License**.

See the `LICENSE` file for details.

## Acknowledgements

Special thanks to the teams and open-source communities behind the technologies used in this project:

- [Microsoft Phi-3 Mini](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [Hugging Face Datasets](https://github.com/huggingface/datasets)
- [PEFT](https://github.com/huggingface/peft)
- [PyTorch](https://pytorch.org/)
- [MLflow](https://mlflow.org/)
- [FastAPI](https://fastapi.tiangolo.com/)

## Author

**Chanuka Welagedara**

Computer Engineering Graduate | Software Engineer | AI/ML Engineer

- GitHub: https://github.com/ChanukaWelagedara
- Portfolio: https://chanuka-welagedara.netlify.app/

For questions, suggestions, or bug reports, please open an issue in this repository.

---

If you find this project interesting, consider giving the repository a ⭐ star!