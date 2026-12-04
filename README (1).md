# Detección de fraude en transacciones PaySim — INF396

## 1. Estructura de archivos

Organizar los archivos del proyecto de la siguiente manera:

```text
proyecto/
├── README.md
├── requirements.txt
├── paysim4.csv
├── main_modular.ipynb
└── fraude/
    ├── __init__.py
    ├── config.py
    ├── data.py
    ├── eda.py
    ├── evaluation.py
    ├── graph_features.py
    ├── hybrid.py
    ├── importance.py
    ├── nn.py
    ├── preprocessing.py
    ├── splits.py
    └── xgb_models.py
```

Los nombres de los archivos deben coincidir con los indicados, sin sufijos de descarga como `(1)` o `(2)`.

## 2. Instalación

Se recomienda utilizar Python 3.11. Abrir una terminal en la carpeta raíz del proyecto y crear un entorno virtual:

```bash
python -m venv .venv
```

Activar el entorno virtual:

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

Instalar las dependencias del proyecto y Jupyter Notebook:

```bash
python -m pip install -r requirements.txt
python -m pip install notebook ipykernel
```

## 3. Ejecución

1. Verificar que `paysim4.csv` se encuentre en la carpeta raíz del proyecto, junto a `main_modular.ipynb`.
2. Iniciar Jupyter Notebook desde la misma carpeta:

   ```bash
   python -m notebook
   ```

3. Abrir `main_modular.ipynb` y seleccionar el kernel correspondiente al entorno virtual creado.
4. Ejecutar todas las celdas en orden mediante **Run All**.
5. Los resultados, tablas y gráficos se visualizarán directamente en el notebook.

**Nota:** el cálculo de variables de grafos y el entrenamiento de los modelos pueden requerir un tiempo considerable, dependiendo de los recursos del equipo.
