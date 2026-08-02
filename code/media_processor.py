import os
import json
import pandas as pd
import numpy as np
import soundfile as sf
import scipy.signal

class MediaProcessor:
    def __init__(self, dataset_dir="dataset"):
        self.dataset_dir = dataset_dir
        self.cache_path = os.path.join(dataset_dir, "media_cache.json")
        self.cache = self.load_cache()

        self.ocr_reader = None
        self.whisper_model = None

        self.images_df = pd.read_csv(os.path.join(dataset_dir, "images.csv")).set_index("image_id").to_dict(orient="index")
        self.voice_notes_df = pd.read_csv(os.path.join(dataset_dir, "voice_notes.csv")).set_index("voice_note_id").to_dict(orient="index")

    def load_cache(self):
        if os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def save_cache(self):
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, indent=2)

    def _init_ocr(self):
        if self.ocr_reader is None:
            import easyocr
            self.ocr_reader = easyocr.Reader(["en"], gpu=False)

    def _init_whisper(self):
        if self.whisper_model is None:
            import whisper
            self.whisper_model = whisper.load_model("tiny")

    def get_image_text(self, image_id):
        if not image_id or pd.isna(image_id):
            return ""
        
        cache_key = f"image_{image_id}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        img_info = self.images_df.get(image_id)
        if not img_info:
            return ""

        rel_path = img_info.get("file_path", "")
        full_path = os.path.join(self.dataset_dir, rel_path)

        if not os.path.exists(full_path):
            return ""

        try:
            self._init_ocr()
            lines = self.ocr_reader.readtext(full_path, detail=0)
            text = " ".join(lines).strip()
        except Exception as e:
            text = ""

        self.cache[cache_key] = text
        self.save_cache()
        return text

    def get_voice_note_text(self, voice_note_id):
        if not voice_note_id or pd.isna(voice_note_id):
            return ""

        cache_key = f"voice_{voice_note_id}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        vn_info = self.voice_notes_df.get(voice_note_id)
        if not vn_info:
            return ""

        rel_path = vn_info.get("file_path", "")
        full_path = os.path.join(self.dataset_dir, rel_path)

        if not os.path.exists(full_path):
            return ""

        try:
            data, sr = sf.read(full_path)
            if data.ndim > 1:
                data = data.mean(axis=1)
            
            target_sr = 16000
            num_samples = int(len(data) * target_sr / sr)
            audio_16k = scipy.signal.resample(data, num_samples).astype(np.float32)

            self._init_whisper()
            res = self.whisper_model.transcribe(audio_16k, fp16=False)
            text = res.get("text", "").strip()
        except Exception as e:
            text = ""

        self.cache[cache_key] = text
        self.save_cache()
        return text

    def process_message_media(self, media_type, media_id):
        if pd.isna(media_type) or not media_type:
            return ""
        if media_type == "image":
            return self.get_image_text(media_id)
        elif media_type == "voice":
            return self.get_voice_note_text(media_id)
        return ""
