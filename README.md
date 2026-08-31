# Food Demand Forecasting for Perishable Raw Materials

This project predicts weekly demand for perishable raw materials used in a food-delivery business. It combines historical demand data, inventory levels, and time-based signals such as week-of-year and weekend effects to estimate upcoming needs and reduce waste.

## Problem addressed
- Excess inventory leads to spoilage and wasted food cost.
- Insufficient inventory causes stock-outs and poor customer experience.
- Weekly demand is strongly affected by seasonality, trends, and operational patterns.

## Solution architecture
1. Historical data is cleaned and enriched with demand-related features.
2. A machine-learning model is trained to forecast next-week demand.
3. The forecast is rendered in a dashboard for business users.
4. The workflow is ready to migrate to IBM Cloud or Watson Machine Learning for deployment.

## Project structure
- `src/forecast_model.py` — data preparation and forecasting logic
- `src/generate_sample_data.py` — synthetic demand dataset generator
- `app.py` — Streamlit dashboard for local visualization
- `tests/test_forecast_model.py` — regression tests for the forecasting pipeline
- `data/raw_material_demand.csv` — sample dataset generated locally

## Quick start

```bash
pip install -r requirements.txt
python src/generate_sample_data.py
streamlit run app.py
```

## Model notes
The default model is a linear regression model using:
- prior demand values (lag 1 and lag 2)
- rolling demand trend
- current inventory on hand
- week-of-year seasonality
- weekend indicator

This is a simple, explainable baseline that can be upgraded to Prophet, XGBoost, or LSTM depending on data depth.

## IBM Cloud / Watson deployment guidance
For production deployment, the model can be packaged and deployed with IBM Cloud services:

- Store the dataset and model artifacts in IBM Cloud Object Storage.
- Use IBM Watson Machine Learning to register and version the trained model.
- Expose the model through a REST endpoint for real-time demand predictions.
- Connect the dashboard to the service for operational visibility and alerts.
- Include monitoring and retraining schedules to adapt to changing demand patterns.

## Example IBM deployment workflow
1. Train the model with production data.
2. Save the model artifact using `joblib`.
3. Upload the artifact to Watson Machine Learning.
4. Deploy a scoring endpoint.
5. Integrate the endpoint into a business dashboard or order-planning system.

## Future enhancements
- Add external drivers such as weather, promotions, and holidays.
- Use a time-series model like Prophet or XGBoost for added accuracy.
- Add business rules for reorder points and safety stock.
- Create alerting for low-inventory and expected stock-out risk.
