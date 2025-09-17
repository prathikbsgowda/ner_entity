# NER Project – Advanced Feature-based Model

## 🚀 Setup

### 1. Create a virtual environment and install dependencies

```bash
# Create virtual environment
python -m venv env

# Activate environment
# Linux/Mac
source env/bin/activate
# Windows
env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Jupyter notebook

```bash
jupyter lab
```

- Open `notebooks/ner_advanced.ipynb`  
- Execute all cells to train and save the model

### 3. Run the FastAPI server

```bash
uvicorn app:app --reload
```

### 4. Access the API

- Interactive docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)  
- Example with `curl`:

```bash
curl -X POST "http://127.0.0.1:8000/predict"      -H "Content-Type: application/json"      -d '{"sentence": "Barack Obama was the 44th President of the United States."}'
```

---

## 🧩 Notes

- Features include:
  - Word shape
  - Prefix & suffix
  - Capitalization
  - Context words
- Model: **Logistic Regression Classifier**
- API: Predicts NER tags for any input sentence

---

## ✅ What you get

✔ A structured project ready to run  
✔ An advanced feature extraction model  
✔ An interactive FastAPI endpoint for testing  
✔ Clear instructions for setup, execution, and testing  

---

## 📂 Project Structure

```
ner_project/
│── app/                # FastAPI application
│   ├── __init__.py
│   ├── main.py
│   └── models/
│── notebooks/          # Jupyter notebooks
│   └── ner_advanced.ipynb
│── data/               # Training data
│── requirements.txt    # Dependencies
│── README.md           # Project instructions
```
