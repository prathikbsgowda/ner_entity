from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import joblib

app = FastAPI(title="NER API")

model, vec = joblib.load('./models/ner_model.pkl')


class Sentence(BaseModel):
    text: str 


def word_shape(word):
    if word.isupper():
        return "all_caps"
    elif word[0].isupper():
        return "capitalized"
    elif word.islower():
        return "all_lower"
    else:
        return "mixed"

def extract_features(sentence, index):
    word = sentence[index][0]
    features = {
        'word.lower()': word.lower(),
        'word.shape()': word_shape(word),
        'prefix-1': word[:1].lower(),
        'prefix-2': word[:2].lower(),
        'prefix-3': word[:3].lower(),
        'suffix-1': word[-1:].lower(),
        'suffix-2': word[-2:].lower(),
        'suffix-3': word[-3:].lower(),
        'is_capitalized': word[0].isupper(),
        'is_digit': word.isdigit(),
    }
    if index > 0:
        prev_word = sentence[index-1][0]
        features.update({
            'prev_word.lower()': prev_word.lower(),
            'prev_word.is_capitalized': prev_word[0].isupper(),
        })
    else:
        features['BOS'] = True
    if index < len(sentence) - 1:
        next_word = sentence[index+1][0]
        features.update({
            'next_word.lower()': next_word.lower(),
            'next_word.is_capitalized': next_word[0].isupper(),
        })
    else:
        features['EOS'] = True
    return features

@app.get("/")
def read_root():
    return {"message": "NER API is running"}

@app.post("/predict")
def predict(sentence: Sentence):
    try:
        words = sentence.text.split()
        features = []
        for index in range(len(words)):
            sent = [(w, 'O') for w in words]
            feat = extract_features(sent, index)
            features.append(feat)

        X = vec.transform(features)
        preds = model.predict(X)
        result = [{"word": word, "predicted_tag": tag} for word, tag in zip(words, preds)]

        return {"predictions": result}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
