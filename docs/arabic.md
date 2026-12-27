# Arabic transcription on CPU

[العربية](#العربية) · [Model card](https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512) · [Field tests](https://github.com/modelscope/FunASR/issues/4266)

Start with **Fun-ASR-MLT-Nano** and voice activity detection (VAD) for short,
clean recordings in Modern Standard Arabic. The smaller language set of
Fun-ASR-Nano does not include Arabic. Use a local WAV with the FunASR CLI or Python API.
Both run on CPU with the published package.

[Open the Arabic demo](https://funaudiollm-fun-asr-nano.hf.space/?demo=mlt-ar). MLT-Nano and Arabic are already selected. Add a short, non-sensitive recording and press **Transcribe**. For private audio, use the local example below.

## Save Arabic subtitles

Install compatible PyTorch and torchaudio builds in your Python environment.
The first run downloads the multilingual checkpoint (about 2 GB) and the
speech detector from Hugging Face. Keep the file name `clip.wav` or replace it
with the path to your recording.

```bash
python -m pip install torch torchaudio
python -m pip install -U funasr
```

Run this command from the folder containing `clip.wav`.

```bash
funasr clip.wav --device cpu --hub hf --model fun-asr-mlt-nano --language ar -f srt -o ./subs
```

Open **`subs/clip.srt`** in a UTF-8 subtitle editor. The timestamps cover
speech intervals detected by VAD. They do not align individual words.
For repeated requests, see the [local server example](https://www.funasr.com/en/docs/command-line.html#multilingual-transcription-on-cpu).

## Transcribe a WAV

The CLI takes `ar`. The direct Python call below uses the model's Arabic
language prompt.

```python
from funasr import AutoModel

model = AutoModel(
    model="FunAudioLLM/Fun-ASR-MLT-Nano-2512",
    hub="hf",
    vad_model="funasr/fsmn-vad",
    vad_kwargs={"max_single_segment_time": 30000},
    device="cpu",
    ncpu=4,
    trust_remote_code=False,
    disable_update=True,
)
result = model.generate(
    input="clip.wav",
    language="阿拉伯语",  # Arabic
    itn=True,
    llm_kwargs={"do_sample": False},
)
print(result[0]["text"])
```

Keep the `language` value as shown. If you have multiple recordings, load
the models once and repeat the `generate` call for each file.

## Check your recordings

- **Room noise.** Record a short phrase and a stretch of quiet in the same
  room. Check that the phrase survives and the quiet clip produces no text.
  [One microphone test](https://github.com/modelscope/FunASR/issues/4266#issuecomment-8108247457)
  kept a 1.5-second phrase intact, but VAD also passed 580 ms of a quiet
  recording and the model returned `فراغ.`. Digital silence alone misses this
  failure. A duration cutoff can also remove short replies.
- **Saudi dialect and numbers.** For an optional comparison, run
  [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) in a separate
  environment on the same files. In a [15-clip comparison](https://github.com/modelscope/FunASR/issues/4266#issuecomment-8100924349)
  it recovered more Saudi speech and a spoken time and digit sequence at
  higher CPU cost. Results on this small set do not establish accuracy for
  other speakers or dialects.
- **Mixed Arabic and English.** Score literal terms such as `git status`
  separately from sentence meaning. Both models missed technical terms in
  the comparison. For a phone number, check the digit sequence and the
  required output format separately. A correct spoken number may still be
  written out as words.

## العربية

[جرّب التفريغ بالعربية على الويب](https://funaudiollm-fun-asr-nano.hf.space/?demo=mlt-ar). تم اختيار النموذج واللغة مسبقًا. أضف تسجيلًا قصيرًا لا يتضمن معلومات خاصة واضغط **Transcribe**. استخدم المثال المحلي أعلاه للتسجيلات الخاصة.

لتفريغ مقاطع قصيرة وواضحة بالعربية الفصحى على المعالج، استخدم
**Fun-ASR-MLT-Nano** مع كاشف النشاط الصوتي. احفظ التسجيل باسم
`clip.wav` وشغّل الأوامر التالية في المجلد نفسه. تخطّ الأمر الأول إذا كان
لديك إصداران متوافقان من PyTorch وtorchaudio.

```bash
python -m pip install torch torchaudio
python -m pip install -U funasr
funasr clip.wav --device cpu --hub hf --model fun-asr-mlt-nano --language ar -f srt -o ./subs
```

افتح ملف `subs/clip.srt` بترميز UTF-8. يحدّد التوقيت بداية كل مقطع
كلامي ونهايته ولا يحدّد توقيت كل كلمة. يُنزّل البرنامج النماذج عند
التشغيل الأول. استخدم `ar` في سطر الأوامر وأبقِ قيمة `language`
كما هي في مثال Python أعلاه.

جرّب عبارة قصيرة ثم سجّل هدوء الغرفة بالميكروفون نفسه. تحقّق من اكتمال
العبارة ومن أن نتيجة التسجيل الهادئ فارغة. في إحدى التجارب مرّر الكاشف
مقطعًا مدته 580 مللي ثانية من تسجيل هادئ، فظهر نص «فراغ» رغم غياب الكلام.

للهجة السعودية والأرقام المنطوقة، يمكنك مقارنة النتيجة مع
**Qwen3-ASR-1.7B** في بيئة منفصلة. راجع المصطلحات التقنية حرفيًا،
وتحقّق من صحة تسلسل الأرقام وطريقة كتابتها كلًّا على حدة.
