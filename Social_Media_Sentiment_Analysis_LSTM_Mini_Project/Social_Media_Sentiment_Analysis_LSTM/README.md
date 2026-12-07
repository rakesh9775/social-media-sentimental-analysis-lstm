# Social Media Sentiment Analysis Using LSTM

## Project overview
A college mini-project demonstrating three-class sentiment classification (positive, negative, neutral) using a Long Short-Term Memory (LSTM) neural network.

## Dataset notice
`dataset/Tweets.csv` is an included **small educational/demo dataset** with 450 labeled example posts (150 per class). It is not a downloaded real-world Twitter archive and is not suitable for claiming real-world performance. For a formal research evaluation, replace it with a properly licensed, representative public dataset and retrain the model.

## Requirements
- Python 3.10–3.12 recommended
- Internet connection for installing Python packages

## Windows setup (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train the LSTM model
```powershell
python train.py
```
Training creates `models/sentiment_lstm.keras`, `models/tokenizer.json`, `models/labels.json`, and `models/training_info.json`.

## Run the web application
```powershell
streamlit run app.py
```
Open the local URL shown in the terminal (usually http://localhost:8501).

## Predict from terminal
```powershell
python predict.py "I really love this new app!"
```

## Main modules
- `train.py`: loads and cleans data, tokenizes text, trains/evaluates an LSTM, and saves model artifacts.
- `predict.py`: predicts sentiment for a single text from the terminal.
- `app.py`: Streamlit interface for entering a post and viewing class probabilities.

## Important academic note
The included dataset is intentionally compact for a fast classroom demonstration. High test accuracy on this dataset does not establish performance on real social-media posts. Clearly state this limitation in your report.
