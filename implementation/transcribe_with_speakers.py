import os
import argparse
import time
import torch
import numpy as np
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline
from datetime import timedelta
from pydub import AudioSegment
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

def format_timestamp(seconds):
    """Convert seconds to HH:MM:SS format"""
    return str(timedelta(seconds=seconds)).split('.')[0]

def transcribe_with_speakers(audio_path, output_path, hf_token=None,
                                    whisper_model="large-v3", device="cuda",
                                    compute_type="float16", batch_size=16,
                                    language=None):
    """
    Transcribe audio with speaker diarization using Whisper and Pyannote
    """
    print(f"Processing {audio_path}...")
    
    # Check if CUDA is available
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = "cpu"
        compute_type = "int8"
    
    # Step 1: Load the Whisper model
    print(f"Loading Whisper {whisper_model} model...")
    model = WhisperModel(whisper_model, device=device, compute_type=compute_type)
    
    # Step 2: Transcribe with word-level timestamps
    print("Generating transcription...")
    segments, info = model.transcribe(
        audio_path, 
        word_timestamps=True,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
        beam_size=5,
        temperature=0.0,
        batch_size=batch_size,
        language=language
    )
    
    segments_list = list(segments)
    
    # Step 3: Load the diarization pipeline
    print("Loading speaker diarization model...")
    if hf_token is None:
        print("Warning: No Hugging Face token provided. You may need one for the diarization model.")
        print("Get a token at https://huggingface.co/settings/tokens")
    
    try:
        diarization_pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token
        )
        
        if device == "cuda":
            diarization_pipeline = diarization_pipeline.to(torch.device("cuda"))
        
        # Step 4: Run diarization
        print("Performing speaker diarization...")
        diarization = diarization_pipeline(audio_path)
        
        # Step 5: Align transcription with speakers
        print("Aligning transcription with speakers...")
        
        # Extract diarization results
        speaker_segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            speaker_segments.append({
                "start": turn.start,
                "end": turn.end,
                "speaker": speaker
            })
        
        # Align segments with speakers
        transcript_data = []
        
        for segment in segments_list:
            # Find the speaker who was talking during this segment
            segment_speakers = []
            segment_start = segment.start
            segment_end = segment.end
            
            for speaker_segment in speaker_segments:
                # Check for overlap
                if (segment_start <= speaker_segment["end"] and 
                    segment_end >= speaker_segment["start"]):
                    # Calculate overlap duration
                    overlap_start = max(segment_start, speaker_segment["start"])
                    overlap_end = min(segment_end, speaker_segment["end"])
                    overlap_duration = overlap_end - overlap_start
                    
                    segment_speakers.append({
                        "speaker": speaker_segment["speaker"],
                        "duration": overlap_duration
                    })
            
            # Assign the speaker with the longest overlap
            if segment_speakers:
                main_speaker = max(segment_speakers, key=lambda x: x["duration"])["speaker"]
            else:
                main_speaker = "Unknown"
            
            timestamp = format_timestamp(segment.start)
            text = segment.text.strip()
            
            if text:  # Only add non-empty segments
                transcript_data.append({
                    "timestamp": timestamp,
                    "speaker": main_speaker,
                    "text": text
                })
    
    except Exception as e:
        print(f"Error during diarization: {e}")
        print("Continuing without speaker identification...")
        
        # Fallback to transcription without speakers
        transcript_data = []
        for segment in segments_list:
            timestamp = format_timestamp(segment.start)
            text = segment.text.strip()
            if text:
                transcript_data.append({
                    "timestamp": timestamp,
                    "speaker": "Speaker",
                    "text": text
                })
    
    # Step 6: Save as docx format
    try:
        from docx import Document
        from docx.shared import Pt
        
        document = Document()
        
        # Add title
        title = os.path.basename(audio_path).split('.')[0]
        document.add_heading(title, 0)
        
        # Add language info
        document.add_paragraph(f"Detected language: {info.language}")
        
        # Add transcript
        for item in transcript_data:
            p = document.add_paragraph()
            p.add_run(f"{item['timestamp']} ").bold = True
            p.add_run(f"[{item['speaker']}] ").italic = True
            p.add_run(item['text'])
        
        document.save(output_path)
        print(f"Transcript saved to {output_path}")
        
    except ImportError:
        print("python-docx not installed. Saving as text file instead.")
        # Save as text file if docx module is not available
        txt_path = output_path.replace('.docx', '.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            for item in transcript_data:
                f.write(f"{item['timestamp']} [{item['speaker']}] {item['text']}\n")
        print(f"Transcript saved to {txt_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transcribe audio with speaker diarization")
    parser.add_argument("audio_path", help="Path to the audio file")
    parser.add_argument("--output", help="Path to save the transcript (default: same as input with .docx extension)")
    parser.add_argument("--hf_token", help="Hugging Face token for accessing the diarization model")
    parser.add_argument("--model", default="large-v3", help="Whisper model size (default: large-v3)")
    parser.add_argument("--device", default="cuda", help="Device to use (cuda, cpu)")
    parser.add_argument("--compute_type", default="float16", help="Compute type (float16, int8)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for processing")
    parser.add_argument("--language", help="Language to transcribe in (e.g., en, es). If not specified, language is auto-detected.")

    args = parser.parse_args()
    
    if not args.output:
        output_path = os.path.splitext(args.audio_path)[0] + ".docx"
    else:
        output_path = args.output
    
    # Install python-docx if not already installed
    try:
        import docx
    except ImportError:
        print("Installing python-docx...")
        os.system("pip install python-docx")
    
    transcribe_with_speakers(
        args.audio_path, 
        output_path,
        hf_token=args.hf_token,
        whisper_model=args.model,
        device=args.device,
        compute_type=args.compute_type,
        batch_size=args.batch_size,
        language=args.language
    )
