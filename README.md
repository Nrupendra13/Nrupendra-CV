# ANPR Project - CNN + Transformer Number Plate Recognition

End-to-end Automatic Number Plate Recognition system using hybrid CNN + Transformer architecture for Indian vehicles.

## Features
- CV-based preprocessing (thresholding, Canny edges, Harris corners)
- EfficientNet-B0 backbone for plate detection
- CRNN + Attention decoder for OCR
- FastAPI REST API
- Docker + Cloud deployment
- Real-time inference

## Dataset
- 1,697 annotated Indian vehicle images
- 982 unique plates across 44 states
- Source: saisirishan/indian-vehicle-dataset (Kaggle)

## Project Structure
- `src/preprocessing/` - CV pipeline and dataset parser
- `src/models/` - Detection and OCR models
- `src/api/` - FastAPI server
- `docker/` - Containerization
- `.github/workflows/` - CI/CD pipeline
