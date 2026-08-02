import os
import json
import asyncio
import imageio_ffmpeg
import shutil

class MultimodalProcessor:
    def __init__(self, media_dir="dataset/media", cache_file="code/multimodal_cache.json"):
        self.media_dir = media_dir
        self.cache_file = cache_file
        self.cache = self._load_cache()
        self._setup_ffmpeg()
        self.whisper_model = None

    def _setup_ffmpeg(self):
        try:
            exe_path = imageio_ffmpeg.get_ffmpeg_exe()
            bin_dir = os.path.dirname(exe_path)
            target_path = os.path.join(bin_dir, 'ffmpeg.exe')
            if not os.path.exists(target_path):
                shutil.copyfile(exe_path, target_path)
            os.environ['PATH'] = bin_dir + os.path.pathsep + os.environ.get('PATH', '')
        except Exception as e:
            print(f"[MultimodalProcessor] Warning setting up ffmpeg: {e}")

    def _load_cache(self):
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                print(f"[MultimodalProcessor] Error loading cache: {e}")
        return {"images": {}, "audio": {}}

    def save_cache(self):
        os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
        with open(self.cache_file, 'w', encoding='utf-8') as f:
            json.dump(self.cache, f, indent=2, ensure_ascii=False)

    def extract_image_text(self, image_id, relative_path):
        if image_id in self.cache["images"]:
            return self.cache["images"][image_id]

        full_path = os.path.join("dataset", relative_path)
        if not os.path.exists(full_path):
            full_path = os.path.join(self.media_dir, "images", f"{image_id}.jpg")

        if not os.path.exists(full_path):
            return ""

        extracted = ""
        try:
            import winrt.windows.media.ocr as ocr
            import winrt.windows.graphics.imaging as imaging
            import winrt.windows.storage as storage

            async def _run_ocr(p):
                abs_p = os.path.abspath(p)
                file = await storage.StorageFile.get_file_from_path_async(abs_p)
                stream = await file.open_async(storage.FileAccessMode.READ)
                decoder = await imaging.BitmapDecoder.create_async(stream)
                bitmap = await decoder.get_software_bitmap_async()
                engine = ocr.OcrEngine.try_create_from_user_profile_languages()
                result = await engine.recognize_async(bitmap)
                return result.text

            extracted = asyncio.run(_run_ocr(full_path))
        except Exception as e:
            print(f"[MultimodalProcessor] OCR error on {image_id}: {e}")

        self.cache["images"][image_id] = extracted
        return extracted

    def transcribe_audio(self, voice_note_id, relative_path):
        if voice_note_id in self.cache["audio"]:
            return self.cache["audio"][voice_note_id]

        full_path = os.path.join("dataset", relative_path)
        if not os.path.exists(full_path):
            full_path = os.path.join(self.media_dir, "audio", f"{voice_note_id}.mp3")

        if not os.path.exists(full_path):
            return ""

        transcription = ""
        try:
            if self.whisper_model is None:
                import whisper
                self.whisper_model = whisper.load_model('tiny', device='cpu')

            res = self.whisper_model.transcribe(full_path, fp16=False)
            transcription = res.get('text', '').strip()
        except Exception as e:
            print(f"[MultimodalProcessor] Whisper error on {voice_note_id}: {e}")

        self.cache["audio"][voice_note_id] = transcription
        return transcription

    def process_all_media(self, data_loader):
        """Pre-processes and caches all images and voice notes."""
        print("[MultimodalProcessor] Processing image OCR...")
        for img_id, img_info in data_loader.images_dict.items():
            self.extract_image_text(img_id, img_info.get('file_path', ''))

        print("[MultimodalProcessor] Transcribing voice notes...")
        for vn_id, vn_info in data_loader.voice_notes_dict.items():
            self.transcribe_audio(vn_id, vn_info.get('file_path', ''))

        self.save_cache()
        print(f"[MultimodalProcessor] Media processing complete. Cached {len(self.cache['images'])} images, {len(self.cache['audio'])} audio notes.")
