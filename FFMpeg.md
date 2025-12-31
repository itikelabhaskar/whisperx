# FFmpeg Research Configuration for Whisper & WhisperX
**Date:** December 31, 2025
**System:** Windows (via `uv` environment)
**Build:** `ffmpeg-2025-12-28-git-full_build` (Gyan.dev)

---

## 1. Why this is the "Best" Build for ASR Research
You are currently running the **Git Master Full Build**, which is superior to the "Essentials" or "Conda" versions for the following reasons:

### ✅ 1. Superior Audio Resampling (`--enable-libsoxr`)
* **The Problem:** Whisper models expect audio input at strictly **16,000 Hz (16kHz)**. Standard FFmpeg resampling uses basic linear interpolation, which can introduce "aliasing" artifacts (distortions) when downsampling from 44.1kHz or 48kHz.
* **The Fix:** This build includes the **SoX Resampler**, widely considered the gold standard for audio resampling. It ensures your training data is clean and artifact-free.

### ✅ 2. GPU Acceleration (`--enable-cuda`, `--enable-nvenc`)
* **The Benefit:** When processing massive video datasets (e.g., extracting audio from 1TB of video), you can offload the decoding to your NVIDIA GPU rather than burning out your CPU.

### ✅ 3. Network Support (`--enable-gnutls`)
* **The Benefit:** Unlike your previous build, this supports HTTPS. You can pipe audio directly from URLs (YouTube, direct links) into your Python scripts without downloading the file to disk first.

---

## 2. Essential Commands for Whisper Fine-Tuning

### A. The "Golden Standard" Preprocessing
Use this command to convert any raw audio/video into the exact format Whisper expects (16kHz, Mono, WAV).

```bash
# -ar 16000: Set sample rate to 16k
# -ac 1: Set audio channels to Mono
# -c:a pcm_s16le: Use uncompressed 16-bit PCM codec (fastest for Python to read)
# -af aresample=resampler=soxr: Use the high-quality SoX resampler

ffmpeg -i input_video.mp4 -vn -c:a pcm_s16le -ar 16000 -ac 1 -af aresample=resampler=soxr output_16k.wav

```

### B. High-Speed Extraction (GPU Accelerated)

If you have a large video file and just want the audio _fast_, use the GPU for decoding.

Bash

```
# -hwaccel cuda: Use NVIDIA GPU to read the file
ffmpeg -hwaccel cuda -i huge_video_file.mkv -vn -c:a pcm_s16le -ar 16000 -ac 1 output.wav
```

### C. Formatting for Diarization (WhisperX)

WhisperX often performs better if the audio is normalized before processing, especially if the source has low volume.

Bash

```
# loudnorm: EBU R128 loudness normalization
ffmpeg -i input.wav -af "loudnorm,aresample=resampler=soxr" -ar 16000 -ac 1 normalized_output.wav
```

### D. Trimming Dataset Segments (Without Re-encoding)

If you need to slice a long audio file into smaller chunks for training without losing quality:

Bash

```
# -ss: Start time
# -to: End time
# -c copy: NO re-encoding (instant speed, 1:1 quality retention)

ffmpeg -i input_16k.wav -ss 00:00:10 -to 00:00:30 -c copy segment_1.wav
```

---

## 3. Python Integration (subprocess)

Since you are using `uv`, you will likely call FFmpeg from Python. Here is the optimal `subprocess` call to pipe raw audio directly to memory (numpy) without temporary files.

Python

```
import subprocess
import numpy as np

def load_audio_ffmpeg(file_path):
    # This command decodes audio to raw PCM s16le bytes and pipes them to stdout
    command = [
        'ffmpeg',
        '-i', file_path,
        '-vn',                      # No video
        '-ar', '16000',             # 16kHz
        '-ac', '1',                 # Mono
        '-af', 'aresample=resampler=soxr', # High quality resampling
        '-f', 's16le',              # Format: Signed 16-bit Little Endian
        '-'                         # Output to Pipe
    ]
    
    process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    
    # Convert raw bytes to float32 numpy array (standard for PyTorch/Whisper)
    audio_data = np.frombuffer(process.stdout, dtype=np.int16).flatten().astype(np.float32) / 32768.0
    
    return audio_data
```

