# INSTALLATION GUIDE: TerraGuard AI

## 1. System Requirements
- **Operating System:** Windows 10/11, Linux, or macOS
- **Python:** Python 3.11 or newer (verified on Python 3.14.7)
- **RAM:** Minimum 4 GB (8 GB+ recommended when processing larger Sentinel-2 scenes)
- **Disk Space:** ~500 MB for Python geospatial packages + storage for satellite GeoTIFFs

---

## 2. Environment Setup

### Step 1: Open Terminal in the Project Folder
Navigate to the root folder containing `app.py` and `requirements.txt`.

### Step 2: Virtual Environment (Recommended)
Create and activate a virtual environment:

**Windows (PowerShell):**
```powershell
python -m venv C:\venvs\terraguard
C:\venvs\terraguard\Scripts\Activate.ps1
```
> **Note for Windows Users:** If your project directory path contains a semicolon `;` (for example, `Disk (D;)`), Python's `venv` refuses to create `.venv` inside that path. Creating the virtual environment in a clean path like `C:\venvs\terraguard` avoids this issue completely.

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Required Packages
```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## 3. Verifying the Installation

Run the automated `pytest` verification suite:
```powershell
python -m pytest -v
```
All tests should pass with zero failures.

---

## 4. Running TerraGuard AI

Start the Streamlit web application:
```powershell
python -m streamlit run app.py
```
If the browser does not open automatically, open the local URL printed in the terminal (typically `http://localhost:8501`).
