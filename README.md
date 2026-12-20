# Would you have survived the Titanic?

An interactive Streamlit app for the Big Data Intelligence term project (Tsinghua University, Group 14).

You board with your family, buy a real 1912 ticket and see your survival chances from three machine learning models trained on the Kaggle Titanic passenger list: Soft Voting, CatBoost and SVM (RBF), all with group survival features.

## Run locally

Use Python 3.12:

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Deploy (Streamlit Community Cloud)

Set the main file path to `app/app.py` and choose Python 3.12 under Advanced settings. The saved models in `results/final_models/group` were trained with the exact versions in `requirements.txt`, so keep those versions pinned.

Data: Kaggle "Titanic - Machine Learning from Disaster" (`data/`). Fonts: Lora and Playfair Display, SIL Open Font License (`app/static/fonts`).
