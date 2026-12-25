![Cover: a low-poly model of the project](docs/cover.jpg)

# Weather Image Classifier

[![tests](https://github.com/FilosofoCaucano/weather-image-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/FilosofoCaucano/weather-image-classifier/actions/workflows/tests.yml)

Classifies weather photos into **11 classes** with a convolutional neural network built by transfer learning on **MobileNetV2** (TensorFlow/Keras). A **Flask** API serves the model and a **React** app lets you upload an image and see the prediction with its confidence.

> **Español:** clasifica fotos del clima en 11 clases, como lluvia, granizo, escarcha o arcoíris, con una red neuronal sobre MobileNetV2. Una API en Flask usa el modelo, y una página en React deja subir una foto y ver la respuesta con su confianza. Acertó el 84,1 % en la prueba.
>
> **Português:** classifica fotos do clima em 11 classes, como chuva, granizo, geada ou arco-íris, com uma rede neural sobre a MobileNetV2. Uma API em Flask usa o modelo, e uma página em React permite enviar uma foto e ver a resposta com a sua confiança. Acertou 84,1% no teste.

![Web app classifying a photo as rainbow with 97.71% confidence](docs/screenshot.png)

**Classes:** dew · fog/smog · frost · glaze · hail · lightning · rain · rainbow · rime · sandstorm · snow

**Result:** 84.1% accuracy on the held-out test set.

- 🎥 Demo video: https://www.youtube.com/watch?v=uvJe98xRPTc
- 📄 Project report (Spanish): [`Redes_Neuronales_proyecto_3.pdf`](Redes_Neuronales_proyecto_3.pdf)

## How it works

1. **Training** (`Backend/model/ModeloImagenClima2.ipynb`): MobileNetV2 pretrained on ImageNet, frozen, with a new head (global average pooling → dense → dropout → softmax). Images are resized to 128×128 and preprocessed with MobileNetV2's `preprocess_input`, both in training and in the API.
2. **API** (`Backend/App.py`): `POST /api/image-classification` receives an image in the `file` field and returns `{"class": "...", "confidence": 97.3}`.
3. **Web app** (`Frontend/`): React + axios, uploads the image to the API and shows the result.

## Project structure

```
Backend/
├── App.py               # Flask API
├── model/               # Training notebooks and trained models (.h5)
├── requirements.txt
└── Dockerfile
Frontend/
├── src/                 # React app (ImageUploader component)
└── Dockerfile
```

## Getting started

The trained model is included in the repo, so you can go straight to step 2. The dataset is not included.

### 1. Train the model (optional)

Put the dataset in `Backend/dataset/dataset/{train,valid,test}/<class>/` and run `Backend/model/ModeloImagenClima2.ipynb`. It saves the model to `Backend/model/model/model/climate_classifier_v3.h5`, which is where the API looks for it. To use another location, set the `MODEL_PATH` environment variable.

### 2. Run the API

```bash
cd Backend
pip install -r requirements.txt
python App.py          # http://localhost:5000
```

### 3. Run the web app

```bash
cd Frontend
npm install
npm start              # http://localhost:3000
```

## Tech stack

Python · TensorFlow/Keras · MobileNetV2 · Flask · React · Docker
