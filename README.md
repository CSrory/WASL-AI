# وصل

تطبيق Streamlit يساعد المريض الأصم والصيدلي على التواصل بلغة الإشارة العربية.

- **واجهة المريض:** يأدي المريض الإشارة أمام الكاميرا، فيتعرّف التطبيق على الجملة ويرسلها للصيدلي نصًا.
- **واجهة الصيدلي:** يقرأ الصيدلي رسالة المريض ويسمعها، ثم يكتب ردّه. الجمل المسجّلة تظهر للمريض بـAvatar يعيد حركة الإشارة من فيديو حقيقي، وبقية الكلام يظهر تهجئةً بصور حروف ArASL.

التطبيق لا يعرض أي إشارة أو ترجمة غير موجودة في البيانات، ويوضّح كل كلمة لا يدعمها القاموس. ولا يقترح أي دواء أو جرعة.

## التشغيل

يحتاج Python 3.11.

```bash
python -m venv app/.venv
app\.venv\Scripts\activate        # على Windows
pip install -r requirements.txt
streamlit run app/main.py
```

أو على Windows: اضغط مرتين على `run_wasl.bat`، وافتح `http://localhost:8501`.

أول تشغيل يحتاج إنترنت لتنزيل قاعدة صور ArASL من Hugging Face، ونماذج تتبّع اليدين من MediaPipe.

## التدريب

- **الحروف (ArASL):** `python train.py --epochs 8`، ويحفظ النموذج في `models/arasl_cnn.pt`.
- **الجمل:**
  1. ضع فيديوهات جمل المريض في `data/sentences/<الجملة>/`.
  2. ضع فيديوهات جمل الصيدلي (للـAvatar) في `data/avatar_videos/<الجملة>/`.
  3. شغّل `python extract_sentences.py` ثم `python train_sentences.py`.

  أو استخدم أزرار قسم «للمطوّرين» داخل التطبيق.

التعرّف على الجمل يتحقق مرتين: نموذج GRU مدرّب على نقاط اليدين والجسم، ومطابقة DTW مع حركة الفيديو المسجّل. وتقدر تحسّنه بزر «اعتمد»، اللي يحفظ إشارتك كمثال تدريب جديد.

## الهيكل

```
app/
  main.py            الواجهتان
  components.py      الكاميرا، مشغّل الصور، الـAvatar، النطق
  landmarks.py       تجهيز نقاط اليدين والجسم
  sentence_model.py  نموذج الجمل والمطابقة
  model.py           نموذج حروف ArASL
  spelling.py        مطابقة النص مع الحروف المتاحة
  avatar.py          قاموس حركات الـAvatar
data/                فيديوهات الجمل والنقاط المستخرجة
models/              النماذج المدرّبة
```

## حدود مهمة

- قاعدة ArASL فيها صور ثابتة لـ32 حرفًا فقط.
- الجمل مدرّبة على عدد قليل من الفيديوهات، فالدقة مع أشخاص آخرين تحتاج تسجيلات أكثر.
- الـAvatar يعيد حركة فيديو مسجّل فقط، ولا يولّد إشارات جديدة.

## المصادر

- قاعدة ArASL: [`pain/ArASL_Database_Grayscale`](https://huggingface.co/datasets/pain/ArASL_Database_Grayscale)، بترخيص CC BY 4.0. Latif et al., *ArASL: Arabic Alphabets Sign Language Dataset*, Data in Brief (2019).
- تتبّع اليدين والجسم: [MediaPipe](https://ai.google.dev/edge/mediapipe).
