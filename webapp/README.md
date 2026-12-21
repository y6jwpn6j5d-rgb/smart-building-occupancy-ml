# Website: Smart Building Occupancy Detector

A small Flask website for the **universal model** of the notebook (sections 5.9 and 6.5). It loads
`models/universal_occupancy_model.joblib`; there is no dataset to choose.

| File | What it does |
|---|---|
| `app.py` | loads the saved model; `/` shows the page, `/api/predict` receives the four readings and returns the prediction and its explanation (JSON) |
| `templates/index.html` | the page: live detector, real moments, evidence, how it was built |
| `static/app.js` | sends the slider values to `/api/predict` and draws the answer (no prediction is calculated in the browser) |
| `static/style.css` | the design |
| `requirements.txt` | only what the website needs (used by the Dockerfile) |

## Run (from the project folder)

```
pip3 install -r requirements.txt
python3 webapp/app.py
```

Open http://127.0.0.1:8000 and stop with Ctrl + C. Port 8000 is used because on a Mac port 5000 is taken by AirPlay
Receiver. Another port: `PORT=8080 python3 webapp/app.py`.

## Docker

```
docker build -t occupancy-detector .
docker run -p 8000:8000 occupancy-detector
```

Then open http://localhost:8000.

## How the explanation is calculated

For Logistic Regression, each reading gets a push = coefficient × (value − training mean) / training standard deviation.
The score is the intercept plus all pushes, and P(occupied) = 1 / (1 + e^−score). The website shows the pushes as bars
and, under "Show the calculation", the numbers themselves.
