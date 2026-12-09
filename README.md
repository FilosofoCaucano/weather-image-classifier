# Weather Image Classifier

Classifies weather photos into 11 categories with a convolutional neural network. Upload an image in the React app and the Flask API returns the predicted class and its confidence.

## Results

| Model | Input | Test accuracy (1,033 images) |
|---|---|---|
| CNN trained from scratch | 64 × 64 | 62.79% |
| **Transfer learning with MobileNetV2** | 128 × 128 | **84.12%** |

The dataset has 6,862 images: dew, fog/smog, frost, glaze, hail, lightning, rain, rainbow, rime, sandstorm and snow. Training, evaluation and confusion matrices are in the notebooks in [`Backend/model`](Backend/model).

## Stack

Python, TensorFlow/Keras, Flask and React.

## Run it

API, on port 5000:

```bash
cd Backend
pip install -r requirements.txt
python App.py
```

Web app, in another terminal:

```bash
cd Frontend
npm install
npm start
```

## More

- [Video demo (Spanish)](https://www.youtube.com/watch?v=uvJe98xRPTc)
- [Project report (Spanish, PDF)](Redes_Neuronales_proyecto_3.pdf)
