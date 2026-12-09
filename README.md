# Agentic AI-Based Fault Diagnosis of the Tennessee Eastman Process (TEP)

## 1. Project Overview

This project presents an **Agentic Artificial Intelligence (AI) framework for fault diagnosis in the Tennessee Eastman Process (TEP)**. It integrates deep learning, explainable AI, process knowledge retrieval, and multi-agent orchestration to identify process faults and provide evidence-based explanations.

The framework uses a Long Short-Term Memory (LSTM) network for fault classification and combines SHAP and LIME to interpret model predictions. A Retrieval-Augmented Generation (RAG) component retrieves relevant process knowledge, while LangGraph coordinates the diagnostic workflow through specialized agents. A Streamlit dashboard provides an interactive interface for fault prediction, explanation, and investigation.

The project implements a Python-based workflow based on the Tennessee Eastman Process benchmark.

## 2. Project Objectives

The main objectives are:

- To develop an LSTM-based model for identifying normal operating conditions and process faults.
- To evaluate the model's fault classification performance.
- To explain model predictions using SHAP and LIME.
- To investigate abnormal process variables and their deviations from normal operating conditions.
- To integrate domain knowledge using a Retrieval-Augmented Generation (RAG) approach.
- To coordinate diagnostic tasks using LangGraph-based agents.
- To develop an interactive Streamlit dashboard for fault diagnosis and investigation.

## 3. Technologies and Tools

| Component | Technology |
|---|---|
| Programming language | Python |
| Development environment | Jupyter Notebook |
| Deep learning | TensorFlow / Keras |
| Fault classification | LSTM |
| Explainable AI | SHAP and LIME |
| Knowledge retrieval | RAG |
| Local language model | Ollama with Qwen3 |
| Embedding model | nomic-embed-text |
| Agent orchestration | LangGraph |
| Dashboard | Streamlit |
| Data processing | NumPy, Pandas, SciPy |
| Model evaluation | Scikit-learn |
| Visualization | Matplotlib |

## 4. Proposed Methodology

The proposed framework consists of the following stages:

### Stage 1: Data Preparation
- Load and process the Tennessee Eastman Process datasets.
- Extract the process variables.
- Organize the data into time-series sequences.
- Apply normalization using the normal training data statistics.
- Prepare training, validation, and testing datasets.

### Stage 2: LSTM-Based Fault Classification
- Develop and train an LSTM-based classification model.
- Classify normal operating conditions and process faults.
- Evaluate the model using independent test data.

### Stage 3: Explainable AI
- Apply SHAP to estimate feature contributions to model predictions.
- Apply LIME to generate local explanations.
- Compare both explanation methods to investigate agreement and discrepancies.

### Stage 4: Process Investigation
- Examine abnormal process variables.
- Compare observed process behaviour with normal operating conditions.
- Identify significant deviations and their temporal behaviour.

### Stage 5: Knowledge-Based Reasoning
- Construct a TEP knowledge base.
- Generate embeddings for knowledge retrieval.
- Retrieve relevant process information using RAG.
- Use the retrieved evidence to support diagnostic explanations.

### Stage 6: Agentic AI Integration
- Develop specialized agents for prediction, explanation, process investigation, and knowledge retrieval.
- Coordinate the diagnostic workflow using LangGraph.
- Combine the outputs to generate a structured diagnostic response.

### Stage 7: Streamlit Dashboard
- Develop an interactive dashboard.
- Allow users to select test sequences.
- Display actual and predicted fault labels and prediction confidence.
- Present explanation results, abnormal variables, and supporting knowledge.
- Display the diagnostic investigation results.

## 5. Model Performance and Experimental Results

The corrected LSTM model was evaluated using an independent test dataset containing 9,000 sequences and 18 represented classes.

| Evaluation metric | Result |
|---|---:|
| Correctly classified sequences | 8,979 |
| Misclassified sequences | 21 |
| Test sequences | 9,000 |
| Test accuracy | 99.7667% |

The reported test accuracy is calculated as:

**Test Accuracy = (8,979 / 9,000) × 100 = 99.7667%**

The SHAP and LIME analyses were also conducted to interpret model predictions and investigate the contribution of process variables.

The RAG knowledge base contains 18 documents organized into 120 chunks, with 768-dimensional embeddings. The retrieval validation achieved 51 successful tests out of 51.

*Note: These results describe the evaluated experimental configuration and do not guarantee equivalent performance on other datasets or real industrial plants.*

## 6. Project Architecture

The overall workflow is:

```text
Tennessee Eastman Process Dataset
              |
              v
       Data Preprocessing
              |
              v
       LSTM Fault Classifier
              |
              v
       Fault Prediction
              |
       +------+------+
       |             |
       v             v
      SHAP          LIME
       |             |
       +------+------+
              |
              v
     Process Investigation
              |
              v
       RAG Knowledge Retrieval
              |
              v
      LangGraph Agent Workflow
              |
              v
       Diagnostic Explanation
              |
              v
       Streamlit Dashboard
```

## 7. Installation and Requirements

### Prerequisites

- Python
- Jupyter Notebook
- Git
- Ollama (for local language-model and embedding services)

Install the required Python packages using:

```bash
pip install numpy pandas scipy scikit-learn tensorflow
pip install matplotlib streamlit shap lime
pip install langgraph langchain-core requests
```

Install Ollama separately and make the required models available:

```bash
ollama pull qwen3:4b
ollama pull nomic-embed-text:latest
```

Package versions may need adjustment depending on the Python and operating-system environment.

## 8. Running the Project

1. Clone or download this repository.
2. Configure the dataset, model, processed-data, and knowledge-base paths.
3. Install the required Python dependencies.
4. Run the data-preprocessing notebook or use the prepared processed datasets.
5. Load the trained LSTM model.
6. Execute the SHAP and LIME explanation workflows.
7. Configure and start the Ollama service for RAG-based reasoning.
8. Run the LangGraph agent workflow.
9. Launch the Streamlit dashboard.

Example dashboard command:

```bash
streamlit run <dashboard_file.py>
```

Replace `<dashboard_file.py>` with the actual dashboard Python filename in the repository.

**Important:** Update any machine-specific file paths before running the project on another computer. Do not rely on absolute paths from the original development machine.

## 9. Repository Contents

The repository is intended to organize the following project components:

- Data preprocessing and preparation notebooks.
- LSTM model development and evaluation.
- Trained model and evaluation outputs, where appropriate.
- SHAP and LIME explanation implementations.
- TEP knowledge-base resources and embedding-generation code.
- LangGraph agent implementation.
- Streamlit dashboard and backend.
- Supporting documentation and configuration files.

The exact contents depend on the files included in the GitHub repository.

## 10. Important Notes on Data and Large Files

The original TEP datasets, processed arrays, and trained model files can be very large.

- Do not upload sensitive information, credentials, API keys, or private configuration files.
- Check GitHub's file-size restrictions before uploading large files.
- Use Git LFS or an appropriate external storage location for large files when necessary.
- Include instructions explaining how to obtain or prepare datasets that are not distributed with the repository.
- Do not commit temporary files, cache folders, or unnecessary generated outputs.

## 11. Limitations and Future Scope

The current framework is an experimental fault diagnosis system developed using benchmark TEP data. Its predictions and explanations depend on the training data, model configuration, and available process knowledge.

Future work may include:

- Improving explanation reliability and consistency.
- Expanding the process knowledge base.
- Enhancing multi-agent coordination and validation.
- Evaluating the framework under additional operating conditions.
- Improving dashboard functionality and diagnostic reporting.
- Investigating deployment with real-time industrial process data.

The current implementation should not be considered a validated real-time industrial control or safety system.

## 12. Conclusion

This project demonstrates the integration of LSTM-based fault classification, SHAP and LIME explainability, process investigation, RAG-based knowledge retrieval, and LangGraph-based agent orchestration for fault diagnosis in the Tennessee Eastman Process.

The proposed framework aims to move beyond fault classification by providing interpretable predictions and knowledge-supported diagnostic explanations through an interactive Streamlit dashboard.

## 13. Keywords

Tennessee Eastman Process, Agentic AI, Fault Diagnosis, LSTM, Explainable Artificial Intelligence, SHAP, LIME, Retrieval-Augmented Generation, RAG, LangGraph, Streamlit, Industrial Artificial Intelligence.
