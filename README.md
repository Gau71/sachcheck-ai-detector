# SachCheck v6: AI writing detector

English text ya paper (PDF / DOCX / TXT) do. Har prose sentence ka score, highlight aur document ka AI % milta hai.
**Ye andaza hai, proof nahi.** Is score se kisi student ya author par faisla mat lo.

## Chalana
```bash
pip install -r requirements.txt
python app/server.py
```
Phir browser mein http://127.0.0.1:8000 kholo. Text computer se bahar nahi jata. Command line: `python predict.py --file paper.txt`

## Kaise kaam karta hai
- RoBERTa-base transformer. Base: `Oxidane/tmr-ai-text-detector` (MIT), do stage mein fine-tune.
- Har sentence 5-sentence ki sliding window mein, aas-paas ke text ke saath score hota hai.
- Heading, table, caption, references score nahi hote. Document % = flag hue sentences ke words / saare prose words.
- Threshold sirf public **human academic validation text** par chuna gaya (1.5% galat-flag target). Turnitin PDF training ya threshold mein use nahi hue.

## Sachche number (bheji gayi int8 model file par)
| Test | AUC | AI pakda (recall) | Human galat-flag | Precision | Balanced accuracy |
|---|---|---|---|---|---|
| (a) Held-out academic, 3,250 chunks | 0.973 | 80.7% | 2.6% | 97.3% | 89.0% |
| (a) Held-out non-academic, 3,496 chunks | 0.941 | 80.9% | 7.4% | 93.6% | 86.8% |
| (c) TextSight 2026, 394 texts | 0.984 | 85.7% | 5.3% | 72.7% | 90.2% |
| (c) WasItAI 2026, 1,124 texts | 0.943 | 75.2% | 5.6% | 96.4% | 84.8% |
| (b) 4 Turnitin PDF, sentence level, 1,346 | 0.671 | 50.3% | 22.5%* | 74.3% | 63.9% |
| (b) 4 Turnitin PDF, alag 3-sentence parts, 332 | 0.663 | 38.9% | 27.5%* | 65.5% | 55.7% |

\* Turnitin ne jise saaf chhoda. Wo text sach mein human hai ya nahi, pata nahi.

| PDF | Turnitin % | Hamara % |
|---|---|---|
| Paper 1 (version A) | 48 | 23 |
| Paper 1 (version B) | 68 | 38 |
| Paper 2 | 58 | 67 |
| Paper 3 | 61 | 51 |

**Turnitin khud se kitna sehmat hai:** pehle do PDF ek hi paper ke do version hain. 78 lagbhag same sentences mein se 23 ka
Turnitin verdict badal gaya (70.5% sehmati). Ek report se doosri ka andaza lagane par balanced accuracy 59-69% aati hai.

PDF test do model version (v5, v6) par chala. Uske baad do bug theek karke (citation ka kachra, int8 batch asar) v6 dobara chala. Number yahi aakhri hain.
Purane 451 parts ki jagah yahan 332 saaf-label parts hain, isliye purane number se seedhi tulna sirf lagbhag hai.

## Alag se ki gayi jaanch
12 asli arXiv papers (2019 se pehle): 2,982 sentences mein se 8 galat flag; 11 papers 0%, ek 2%.
Claude ke likhe 5 naye sections: 100%, 100%, 93%, 79%, aur numbers se bhara results section 0%. AI side ka sample bahut chhota hai.

## Kahan kamzor hai
- Numbers se bhara AI text (results section) aksar poora chhoot jata hai.
- "Humanizer" se badla AI text: zyadatar tools par sirf 10-25% pakda.
- Claude Opus 5 ke akele encyclopedia jaise text: 4/12. Training mein na dikhe gpt-5-nano ke paraphrase: 40%.
- Human news / article / web text par 12-16% galat-flag. Ye academic prose ke liye bana hai.
- Non-native authors ke human papers par 7.7% galat-flag.
- Hindi / Hinglish support nahi. 300 se kam words par bharosa mat karo.

## Browser demo
`python web/start.py` (kuch install nahi karna). Score Python app se kuch points alag ho sakta hai.

## Dobara train karna
`scripts/`: download_data, build_data, train (stage 1, `--frac 0.7`), build_stage2, train (`--extra --frac 0.15`, base = stage 1), export_onnx, evaluate.
Data licence alag-alag hain (kuch CC BY-SA, `heterogeneous-ai-spans` mixed terms). Commercial use se pehle inhe check karo.
`private/` mein aapke Turnitin sentences hote hain; use share mat karo.
