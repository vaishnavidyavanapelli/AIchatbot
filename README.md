# College FAQ Chatbot

A beginner-friendly FAQ chatbot built with Python, Pandas, scikit-learn and Streamlit.

## Project files

- `chatbot.py` — chatbot logic and Streamlit user interface
- `faq_dataset.csv` — sample college FAQ questions and answers
- `requirements.txt` — Python package dependencies

## 1. Install Python

Install Python 3.10 or newer. During installation on Windows, select **Add Python to PATH**.

## 2. Open the project folder

Extract the ZIP file. Open the extracted `FAQ_Chatbot` folder in VS Code.

## 3. Install dependencies

Open the VS Code terminal in the project folder and run:

```bash
python -m pip install -r requirements.txt
```

## 4. Run the chatbot

```bash
python -m streamlit run chatbot.py
```

Streamlit will show a local URL in the terminal (usually `http://localhost:8501`). Open it in your browser.

## 5. Customize the FAQ dataset


Open `faq_dataset.csv` in Excel or a text editor. Add more rows using these two column names:

- `question`
- `answer`

Keep the first row as the CSV header. Save the file and restart the Streamlit app if needed.

## How it works

1. Loads FAQ questions and answers from the CSV file.
2. Cleans text by converting it to lowercase and removing punctuation.
3. Converts FAQ questions into TF-IDF vectors.
4. Converts the user's question into a TF-IDF vector.
5. Uses cosine similarity to find the closest FAQ.
6. Returns the corresponding answer if the similarity score meets the threshold.

## Notes

- This is a retrieval-based chatbot, not a generative AI chatbot.
- The similarity threshold (`0.15`) in `chatbot.py` can be adjusted after testing.
- The included FAQ data is sample content. Replace it with accurate information for your college or chosen topic.
