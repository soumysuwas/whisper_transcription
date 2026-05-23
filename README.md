# Whisper Transcription Pipeline

A fast and efficient audio transcription pipeline using [faster-whisper](https://github.com/SYSTRAN/faster-whisper). This tool supports batch processing of audio files and outputs transcripts in Word (.docx) format with timestamps.

## Features

- **High Performance:** Uses `faster-whisper` for optimized inference.
- **Batch Processing:** Transcribe single files or entire directories.
- **Formatted Output:** Generates Word documents with bold timestamps.
- **Language Detection:** Automatically detects the language of the audio.
- **GPU Acceleration:** Fully supports CUDA for rapid transcription.

## Installation

### Manual Setup

```bash
conda create -n whisper_env python=3.9 -y
conda activate whisper_env
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
conda install -c pkgs/main cudnn=9.1.1.17=cuda12_1 -y
conda install -c conda-forge ffmpeg pandas numpy tqdm python-docx -y
pip install faster-whisper
conda install -c conda-forge sympy=1.13.1 -y
conda install -c conda-forge hf-xet -y
```

### Setup from Environment File

```bash
conda env create --name whisper_env --file full-env.yml
```

## Usage

### Batch Transcription

To transcribe all audio files in a directory:

```bash
python implementation/batch_transcribe.py audio_files --output_dir transcript
```

### Options

- `--model`: Whisper model size (default: `large-v3`)
- `--device`: Device to use (`cuda` or `cpu`)
- `--batch_size`: Batch size for processing (default: `16`)
- `--language`: Specify language code (e.g., `en`, `es`) for better accuracy.

## Project Structure

- `implementation/`: Core transcription scripts.
- `audio_files/`: Default directory for input audio.
- `transcript/`: Default directory for output transcripts.
- `Whisper_Transcription_Pipeline.ipynb`: Interactive Jupyter notebook.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
