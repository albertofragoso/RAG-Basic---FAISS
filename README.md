# RAG Basic - FAISS 🚀

Este repositorio contiene una implementación básica de un sistema de **Generación Aumentada por Recuperación (RAG)** utilizando **FAISS** (Facebook AI Similarity Search) para el almacenamiento y búsqueda de vectores.

El proyecto está diseñado para procesar documentos (PDFs y archivos de texto), generar embeddings utilizando modelos de HuggingFace y responder preguntas basadas en el contexto recuperado.

## 📁 Estructura del Proyecto

*   `rag_system.py`: Lógica principal del sistema RAG.
*   `crear_pdf_prueba.py`: Script de utilidad para generar documentos PDF de prueba.
*   `test_embeddings.py`: Script para verificar el funcionamiento de los embeddings.
*   `docs/`: Carpeta que contiene los documentos de origen (procesados por el RAG).
*   `requirements.txt`: Dependencias necesarias para ejecutar el proyecto.

## 🛠️ Requisitos e Instalación

1.  **Clonar el repositorio:**
    ```bash
    git clone https://github.com/tu-usuario/rag-basic-faiss.git
    cd rag-basic-faiss
    ```

2.  **Crear un entorno virtual:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # En Windows: venv\Scripts\activate
    ```

3.  **Instalar dependencias:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configurar variables de entorno:**
    Crea un archivo `.env` basado en el siguiente esquema:
    ```env
    OPENAI_API_KEY=tu_api_key_aqui
    ```

## 🚀 Uso

### 1. Generar documentos de prueba
Si no tienes documentos en la carpeta `docs/`, puedes usar el script de prueba:
```bash
python crear_pdf_prueba.py
```

### 2. Ejecutar el sistema RAG
El componente principal procesará los documentos en `docs/` y creará un índice en la carpeta `vector_store_index`.
```bash
python rag_system.py
```

## 🧠 Tecnologías Utilizadas

*   **LangChain**: Framework para orquestar el flujo de LLM y RAG.
*   **FAISS**: Base de datos vectorial de alto rendimiento.
*   **HuggingFace Embeddings**: Para la vectorización de texto.
*   **PyPDF / Unstructured**: Para el procesamiento de documentos.

---
Proyecto desarrollado como parte de la formación en Ingeniería de IA.
