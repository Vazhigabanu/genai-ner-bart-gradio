## Development of a Named Entity Recognition (NER) Prototype Using a Fine-Tuned BART Model and Gradio Framework

### AIM:
To design and develop a prototype application for Named Entity Recognition (NER) by leveraging a fine-tuned BART model and deploying the application using the Gradio framework for user interaction and evaluation.

### PROBLEM STATEMENT:

 To develop an intelligent Named Entity Recognition (NER) system that automatically identifies and classifies important information from unstructured text. The system uses a pre-trained fine-tuned BART model to recognize entities such as Person (PER), Location (LOC), and Organization (ORG). The Gradio framework is used to create a simple user interface that allows users to enter text and view the identified entities along with their entity labels and confidence scores.

### DESIGN STEPS:

### STEP 1: Install and Import Required Libraries

- Install the required libraries such as Transformers, PyTorch, and Gradio.
- Import the necessary Python packages.
- Load the fine-tuned BART model and tokenizer.
  
### STEP 2: Develop the NER Model

- Create a function to accept input text from the user.
- Pass the input text to the tokenizer.
- Use the BART model to predict named entities.
- Extract entity names, entity labels, and confidence scores.
  
### STEP 3: Develop and Deploy Gradio Interface

- Create a Gradio interface with a text input and output section.
- Connect the NER prediction function to the interface.
- Launch the application.
- Enter sample sentences and verify the identified entities.

### PROGRAM:
```
# Install required libraries
!pip install transformers torch gradio

# Import required libraries
import torch
import gradio as gr
from transformers import pipeline

# Load the fine-tuned NER model
model_name = "dslim/bert-base-NER"

ner = pipeline(
    "ner",
    model=model_name,
    aggregation_strategy="simple"
)

# Function for Named Entity Recognition
def extract_entities(text):

    if not text.strip():
        return "Please enter some text."

    results = ner(text)

    output = []

    for entity in results:
        output.append({
            "Entity": entity["word"],
            "Type": entity["entity_group"],
            "Confidence": round(entity["score"], 4)
        })

    if not output:
        return "No named entities found."

    return output

# Create Gradio interface
demo = gr.Interface(
    fn=extract_entities,
    inputs=gr.Textbox(
        lines=5,
        placeholder="Enter your text here..."
    ),
    outputs=gr.JSON(label="Recognized Entities"),
    title="Named Entity Recognition System",
    description="Identify Person, Organization and Location entities from text."
)

# Launch application
demo.launch(share=True)

```

### OUTPUT:

<img width="1481" height="1025" alt="Screenshot 2026-12-01 154604" src="https://github.com/user-attachments/assets/8ba6655c-8267-476d-9e3d-5ab588274f47" />

<img width="1363" height="877" alt="Screenshot 2026-12-01 154847" src="https://github.com/user-attachments/assets/ffbdde4a-d969-472e-8e1f-b69eb5e3dfd0" />

<img width="1372" height="890" alt="Screenshot 2026-12-01 162604" src="https://github.com/user-attachments/assets/bc4827a1-d082-4b6e-beb9-5dbb2f1f0c0d" />

### RESULT:

Thus, the Named Entity Recognition (NER) prototype was successfully designed and developed using the Hugging Face Transformers library and Gradio framework. The application identifies and classifies named entities such as Person, Location, and Organization from user-provided text and displays the results with confidence scores through an interactive interface.
