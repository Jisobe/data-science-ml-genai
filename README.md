# Data Science, Machine Learning and a RAG Chatbot

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)
![Gradio](https://img.shields.io/badge/Gradio-F97316?logo=gradio&logoColor=white)
![Status: completed coursework](https://img.shields.io/badge/status-completed%20coursework-lightgrey)

> [!NOTE]
> **Completed coursework, Fall 2026.** These are my assignments for Perspective of Data Science, at [Wichita State University](https://www.wichita.edu/). The repo is no longer maintained.

Over three assignments, this course went from statistics to machine learning to generative AI. The highlight is a **retrieval-augmented generation (RAG) chatbot** that answers questions about WSU's MS in Computer Science program from official university pages, with citations.

| Assignment | Topic | What I built |
| --- | --- | --- |
| [HW1](hw1/) | Data science fundamentals | Cleaning, exploratory analysis, charts and hypothesis tests on four datasets |
| [HW2](hw2/) | Machine learning | 5 regression and 7 classification models, compared on the same test sets |
| [HW3](hw3/) | Generative AI | Prompt engineering experiments with an open-source LLM, then a RAG chatbot with tools and a web interface |

## HW3: An admissions chatbot built on RAG

![Gradio chatbot answering whether the GRE is required](hw3/screenshots/gradio_chatbot.png)

The assistant answers prospective students' questions using only official WSU pages. It shows the passages it retrieved and the tool it chose, and it cites its sources. When the sources don't answer a question, it says so instead of guessing.

```mermaid
flowchart LR
    Q[Student question] --> R{Rule-based router}
    R -->|most questions| S[Semantic search]
    R -->|credit math| C[Credit calculator]
    R -->|known conflict| P[Conflict register]
    S --> E[Top 4 passages<br/>with similarity scores]
    C --> G
    P --> G
    E --> G[Grounded prompt<br/>with numbered evidence]
    G --> L[Qwen2.5-1.5B-Instruct]
    L --> A[Answer with citations<br/>or 'insufficient information']
```

**How it works:**

- **Knowledge base:** text from 7 official WSU sources, scraped with `requests` and BeautifulSoup, cleaned and cached as a dated snapshot.
- **Retrieval:** the text is split into 72 chunks of about 120 words. I chose that size by testing 60, 120 and 200 words on a development set. The chunks are embedded with `all-MiniLM-L6-v2`, and the 4 closest matches are retrieved by cosine similarity.
- **Tools:** a deterministic router picks one of three tools. It's more reliable than asking a 1.5-billion-parameter model to produce tool calls, and a cleverly worded question can't trick it into calling a tool.
- **Conflicting sources:** the program page and the graduate catalog describe the GRE requirement differently. The chatbot quotes both and tells the student to confirm with the program.
- **Interface:** a Gradio app that shows the answer, the tool chosen, source links and the retrieved passages.

### How well it worked

I tested it on 14 questions, covering admissions, credits, degree options and questions the sources can't answer. I graded each answer by hand and with an automatic scorer.

![Chatbot evaluation: outcomes, results by category and tool selection](screenshots/hw3-chatbot-evaluation.png)

- **Retrieval** found an expected source for all 12 questions that had one, and no answer cited evidence it wasn't given.
- **Answers** were harder. My manual review passed 5, marked 5 partly correct and failed 4. The small model sometimes ignored its evidence. In the screenshot above, it reverses the catalog's GRE rule for applicants with degrees from outside the U.S.
- **Rewriting the prompt** raised the automatic pass count from 3 to 7 and cut failures from 5 to 2.
- **Compared with no retrieval**, RAG gave WSU's actual rules. Without it, the model gave generic answers and wrong numbers, such as a 2.75 minimum GPA when the real minimum is 3.0.

My write-up ends with five improvements. They include hybrid keyword and embedding search with re-ranking, and checking each claim in an answer against its cited passage.

### Prompt engineering

Before building the chatbot, I asked the same LLM five machine learning questions using three prompt styles: zero-shot, few-shot and structured role-based. Each of the 15 answers was scored by code and by hand.

![Prompt style comparison by rubric criteria and by question](screenshots/hw3-prompt-comparison.png)

The structured prompt scored best overall: 0.67, against 0.59 for few-shot and 0.58 for zero-shot. A sensitivity check made the result less clear-cut. When I dropped the two criteria only the structured prompt asked for (an example and a pitfall), it fell to last place, though it still led on my manual scores alone. The prompt controlled the format of an answer more than its accuracy.

## HW2: Comparing machine learning models

All models were built with scikit-learn on a fixed 80/20 split. Scalers were fit on the training data only, so no information from the test set leaked into training.

**Regression:** predicting California median house values (20,640 districts) with five algorithms. Gradient boosting performed best, with an R² of 0.84 and an RMSE of about $46,000.

![RMSE and R² for five regression models](screenshots/hw2-regression-comparison.png)

**Classification:** labeling tumors in the Breast Cancer Wisconsin dataset as malignant or benign with seven algorithms. Malignant was treated as the positive class. Logistic regression and SVM tied for the best F1 score, 0.976, with 98.2% accuracy.

![F1 scores for seven classification models](screenshots/hw2-classification-f1.png)

## HW1: Data science fundamentals

There's one notebook per dataset: Titanic passengers, student test scores, medical insurance charges and car fuel economy. Each one covers data cleaning with each decision explained, exploratory analysis, charts and a two-sample hypothesis test.

![Insurance charges by age, split by smoking status and BMI](screenshots/hw1-insurance-charges.png)

| Dataset | Question | Result |
| --- | --- | --- |
| Titanic | Did survivors pay different fares? | Yes (z = 6.76, p < 0.001) |
| Student performance | Does a test-prep course change math scores? | Yes (z = 5.79, p < 0.001) |
| Medical insurance | Do smokers pay different charges? | Yes (z = 32.74, p ≈ 0) |
| Fuel economy | Do U.S. and Japanese cars differ in MPG? | Yes (z = 13.03, p < 0.001) |

For extra credit, I tested whether survivors' and non-survivors' ages differed. The result was significant at α = 0.05 (p = 0.041) but not at α = 0.01, which shows how much the conclusion depends on the significance level you pick.

## Run it

Each assignment has its own `requirements.txt`. HW3 was tested with Python 3.12, and it downloads its models from Hugging Face on the first run.

```bash
cd hw3                       # or hw1 or hw2
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter          # hw1 and hw2 don't list it
jupyter notebook
```

## What's in this repo

```text
data-science-ml-genai/
├── hw1/            # Four notebooks, one per dataset, plus the CSVs
├── hw2/            # Regression and classification notebook
├── hw3/            # LLM, prompt engineering and RAG notebook
│   ├── data/       # Cached WSU source pages and the cleaned snapshot
│   ├── outputs/    # Prompt experiment, chunk and evaluation results as CSV
│   └── screenshots/
└── screenshots/    # Charts used in this README
```

**Credit:** the instructor provided the assignment prompts, the HW1 datasets and the course tutorials. The tutorials and assignment handouts aren’t included here. The notebooks, analysis and chatbot are my own work, and HW3 used the course tutorials as a starting point for its workflow.
