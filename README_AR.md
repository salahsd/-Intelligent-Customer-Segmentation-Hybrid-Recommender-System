# 🧠 نظام ذكي لتقسيم العملاء والتوصيات الهجينة

![Python Version](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-00a393.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B.svg)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-336791.svg)
![Redis](https://img.shields.io/badge/Redis-7-dc382d.svg)
![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED.svg)

هذا المشروع عبارة عن بيئة عمليات تعلم آلة (MLOps) احترافية ومتكاملة مبنية على **مجموعة بيانات Olist للتجارة الإلكترونية البرازيلية**. يتميز المشروع بعملية ETL مؤتمتة، وتقسيم العملاء باستخدام خوارزمية K-Means، ومحرك توصيات هجين يتم تقديمه عبر واجهة برمجة تطبيقات (REST API) عالية الأداء ولوحة معلومات (Dashboard) تفاعلية ومتميزة.

*[Read this in English](README.md)*

---

## 🚀 المميزات

*   **خط أنابيب ETL مؤتمت:** يقوم بتنظيف والتحقق من صحة وتحميل 9 مجموعات بيانات خام إلى قاعدة بيانات علائقية PostgreSQL منظمة.
*   **تقسيم العملاء (K-Means):** تجميع العملاء بناءً على تحليل RFM (الحداثة، التكرار، القيمة النقدية) والميزات السلوكية. يتم تقييم النماذج تلقائياً باستخدام طريقتي Elbow و Silhouette.
*   **محرك توصيات هجين:** يجمع بين التصفية التعاونية (Collaborative Filtering)، والتصفية القائمة على المحتوى (Content-Based Filtering)، والاعتماد على المنتجات الشائعة. يتم وزن استراتيجيات التوصية ديناميكياً بناءً على الشريحة المحددة للمستخدم.
*   **واجهة برمجة تطبيقات عالية الأداء (FastAPI):** تقدم التوصيات وبيانات الشرائح بأوقات استجابة أقل من مللي ثانية باستخدام **Redis** للتخزين المؤقت (Caching).
*   **لوحة معلومات تفاعلية متميزة (Streamlit):** توفر واجهة مستخدم حديثة ذات مظهر داكن (Dark-themed) لاستكشاف مؤشرات الأداء الرئيسية (KPIs)، وتصور شرائح العملاء ثلاثية الأبعاد، وتحليل اتجاهات المبيعات، وفحص ملفات تعريف العملاء الفردية والتوصيات في الوقت الفعلي.
*   **معبأ بالكامل (Containerized):** نشر سهل باستخدام `docker-compose` لقاعدة البيانات، ذاكرة التخزين المؤقت، واجهة برمجة التطبيقات، ولوحة المعلومات.

---

## 🏗️ الهيكلية

1.  **طبقة البيانات:** PostgreSQL (البيانات العلائقية)، Redis (ذاكرة التخزين المؤقت في الذاكرة).
2.  **خط المعالجة:** Python (`pandas`، `scikit-learn`، `SQLAlchemy`).
3.  **طبقة التقديم (Serving):** FastAPI (`uvicorn`، `pydantic`).
4.  **طبقة العرض:** Streamlit (`plotly`).

---

## 📁 هيكل المشروع

```text
Ecommerce_Project1.1/
├── data/
│   ├── raw/                  # مجموعات بيانات Olist الخام بصيغة CSV
│   └── processed/            # الميزات المستخرجة ومقاييس التقييم
├── docker/
│   ├── init.sql              # إعداد مخطط قاعدة البيانات
│   ├── Dockerfile.api        # إعداد حاوية FastAPI
│   └── Dockerfile.dashboard  # إعداد حاوية Streamlit
├── models/                   # نماذج تعلم الآلة المتسلسلة (.joblib)
├── notebooks/                # دفاتر Jupyter للتحليل الاستكشافي (EDA)
│   ├── 01_data_exploration.ipynb
│   ├── 02_rfm_analysis.ipynb
│   └── 03_segmentation_insights.ipynb
├── scripts/
│   └── run_full_pipeline.py  # نقطة الدخول الرئيسية لتشغيل خط أنابيب تعلم الآلة بالكامل
├── src/
│   ├── api/                  # تطبيق FastAPI ونقاط النهاية (Endpoints)
│   ├── dashboard/            # تطبيق لوحة معلومات Streamlit المتميزة
│   ├── etl/                  # نصوص استخراج، تحويل، وتحميل البيانات
│   ├── features/             # هندسة الميزات (RFM وميزات المنتجات)
│   ├── models/               # نماذج تعلم الآلة (التجميع، التعاوني، القائم على المحتوى)
│   ├── utils/                # اتصالات قاعدة البيانات، عميل Redis، التسجيل (Logging)
│   └── config.py             # الإعدادات المركزية (Pydantic Settings)
├── tests/                    # مجموعة اختبارات Pytest
├── docker-compose.yml        # تنسيق جميع الخدمات
├── requirements.txt          # الاعتماديات (مكتبات بايثون)
└── .env.example              # قالب متغيرات البيئة
```

---

## ⚙️ كيفية التشغيل

### الطريقة الأولى: استخدام Docker (موصى به)

1.  **قم باستنساخ المستودع وانتقل إلى مجلد المشروع.**
2.  **إعداد متغيرات البيئة:**
    ```bash
    cp .env.example .env
    # قم بتعديل المتغيرات إذا لزم الأمر
    ```
3.  **ابدأ جميع الخدمات (PostgreSQL, Redis, API, Dashboard):**
    ```bash
    docker-compose up -d
    ```
4.  **تشغيل خط أنابيب تعلم الآلة (ML Pipeline)** (يستخرج البيانات، يدرب النماذج، ويحفظ النتائج):
    ```bash
    # قم بتشغيل هذا داخل بيئتك المحلية أو داخل حاوية
    python -m scripts.run_full_pipeline
    ```
5.  **الوصول إلى التطبيقات:**
    *   **توثيق API (Swagger UI):** [http://localhost:8000/docs](http://localhost:8000/docs)
    *   **لوحة المعلومات (Dashboard):** [http://localhost:8501](http://localhost:8501)

### الطريقة الثانية: الإعداد المحلي (بدون Docker)

1.  تأكد من تثبيت وتشغيل **PostgreSQL** و **Redis** محلياً.
2.  قم بإنشاء بيئة افتراضية وتثبيت الاعتماديات:
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # على ويندوز: .venv\Scripts\activate
    pip install -r requirements.txt
    ```
3.  قم بتكوين ملف `.env` الخاص بك ببيانات اعتماد قاعدة البيانات المحلية الخاصة بك.
4.  قم بتشغيل خط الأنابيب:
    ```bash
    python -m scripts.run_full_pipeline
    ```
5.  ابدأ واجهة برمجة التطبيقات (API):
    ```bash
    uvicorn src.api.main:app --reload --port 8000
    ```
6.  ابدأ لوحة المعلومات (Dashboard):
    ```bash
    python -m streamlit run src/dashboard/app.py --server.port 8501
    ```

---

## 📊 التحليل الاستكشافي للبيانات (EDA)

تحقق من مجلد `notebooks/` للحصول على تحليل مفصل:
*   `01_data_exploration.ipynb`: نظرة عامة على البيانات الخام وتنظيفها.
*   `02_rfm_analysis.ipynb`: تحليل قيمة العملاء.
*   `03_segmentation_insights.ipynb`: تعمق في مجموعات K-Means والرؤى القابلة للتنفيذ للأعمال.

---

## 🛠️ نقاط نهاية API (Endpoints)

*   `GET /health`: فحص حالة النظام.
*   `GET /api/v1/segments`: يُرجع إحصائيات ملخصة لجميع شرائح العملاء.
*   `GET /api/v1/customers/{customer_id}/segment`: احصل على الشريحة المحددة لعميل معين.
*   `GET /api/v1/customers/{customer_id}/recommendations?top_n=10`: احصل على توصيات منتجات مخصصة باستخدام المحرك الهجين.

---

## 📝 الترخيص

هذا المشروع مرخص بموجب ترخيص MIT. مجموعة البيانات المستخدمة هي مجموعة بيانات متجر Olist المتاحة للجمهور من Kaggle.
