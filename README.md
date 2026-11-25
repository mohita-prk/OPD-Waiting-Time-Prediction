# OPD Pulse

Course: SCSE3040  
Group: G118  
Problem: MP224

## Group members

- S24CSEU0340 - Mohita Purohit
- S24CSEU0404 - SARVAPRIYA HARSH
- S24CSEU0371 - Rohan Garg

OPD Waiting Time Prediction for a fictional Guwahati District Hospital.

## Docker

Build the API image:

```powershell
docker build -t mp224-api:1.0 .
```

Run the container:

```powershell
docker run --rm -p 8000:8000 --name mp224-api mp224-api:1.0
```

Verify health:

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/health"
```

Example prediction request:

```powershell
$body = @{
  patients_ahead = 20
  doctors_on_duty = 4
  arrival_hour = 10
  avg_consult_min = 12.5
  lab_tests_pending = 8
  distance_km = 12.4
  department = "General"
  wing = "Old Wing"
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri "http://localhost:8000/predict" -ContentType "application/json" -Body $body
```

Stop the container:

```powershell
docker stop mp224-api
```

## Frontend

Start the API, then run the web interface:

```powershell
cd app/frontend
npm run dev
```

The frontend uses `VITE_API_URL` when set, and otherwise connects to `http://localhost:8000`.

## Kubernetes

Apply the API Deployment and NodePort Service:

```powershell
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
```
