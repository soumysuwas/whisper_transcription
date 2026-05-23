import os
import argparse
import time
from faster_whisper import WhisperModel, BatchedInferencePipeline
import torch
import pandas as pd
from datetime import timedelta

def format_timestamp(seconds):
    """Convert seconds to HH:MM:SS format"""
    return str(timedelta(seconds=seconds)).split('.')[0]

def transcribe_audio(audio_path, output_path, model_size="large-v3",
                             device="cuda", compute_type="float16", batch_size=16,
                             language=None):
    """
    Transcribe audio using Whisper model and save the transcript with timestamps
    similar to the ElevenLabs Scribe format.
    """
    print(f"Loading Whisper {model_size} model...")
    
    # Check if CUDA is available
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = "cpu"
        compute_type = "int8"
    
    # # Initialize the Whisper model
    # model = WhisperModel(model_size, device=device, compute_type=compute_type)
    
    # print(f"Transcribing {audio_path}...")
    # start_time = time.time()

    # # Run transcription with word-level timestamps
    # segments, info = model.transcribe(
    #     audio_path, 
    #     word_timestamps=True,
    #     vad_filter=True,
    #     vad_parameters=dict(min_silence_duration_ms=500),  # Adjust for natural pauses
    #     beam_size=5,
    #     best_of=5,
    #     temperature=0.0
    #     ,batch_size=batch_size
    # )

    # Initialize the Whisper model
    base_model = WhisperModel(model_size, device=device, compute_type=compute_type)
    
    # Create a batched model if batch_size > 1
    if batch_size > 1:
        print(f"Using batched inference with batch_size={batch_size}")
        model = BatchedInferencePipeline(model=base_model)
        # For batched model, we can use batch_size parameter
        transcribe_params = {
            "word_timestamps": True,
            "vad_filter": True,
            "vad_parameters": dict(min_silence_duration_ms=500),
            "beam_size": 5,
            "best_of": 5,
            "temperature": 0.0,
            "batch_size": batch_size,
            "language": language
        }
    else:
        model = base_model
        # For regular model, don't include batch_size
        transcribe_params = {
            "word_timestamps": True,
            "vad_filter": True,
            "vad_parameters": dict(min_silence_duration_ms=500),
            "beam_size": 5,
            "best_of": 5,
            "temperature": 0.0,
            "language": language
        }
    
    print(f"Transcribing {audio_path}...")
    start_time = time.time()
    
    # Run transcription with appropriate parameters
    segments, info = model.transcribe(audio_path, **transcribe_params)
    
    
    # Process the segments
    transcript_data = []
    
    print(f"Detected language: {info.language} with probability {info.language_probability:.2f}")
    print(f"Total audio duration: {format_timestamp(info.duration)}")

    # Convert generator to list to process it
    # segments_list = list(segments)
    
    # for segment in segments_list:
    #     timestamp = format_timestamp(segment.start)
    #     text = segment.text.strip()
    #     if text:  # Only add non-empty segments
    #         transcript_data.append({
    #             "timestamp": timestamp,
    #             "text": text
    #         })


    print(f"Detected language: {info.language} with probability {info.language_probability:.2f}")
    print(f"Total audio duration: {format_timestamp(info.duration)}")
    
    # Process segments directly from the generator to show progress
    for segment in segments:
        # Calculate progress based on segment end time
        progress = min(segment.end / info.duration, 1.0) * 100
        print(f"Progress: {progress:.1f}% - Processing segment at {format_timestamp(segment.start)}")
        
        timestamp = format_timestamp(segment.start)
        text = segment.text.strip()
        if text:  # Only add non-empty segments
            transcript_data.append({
                "timestamp": timestamp,
                "text": text
            })
    
    # Save as docx format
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
            p.add_run(item['text'])
        
        document.save(output_path)
        print(f"Transcript saved to {output_path}")
        
    except ImportError:
        print("python-docx not installed. Saving as text file instead.")
        # Save as text file if docx module is not available
        txt_path = output_path.replace('.docx', '.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            for item in transcript_data:
                f.write(f"{item['timestamp']} {item['text']}\n")
        print(f"Transcript saved to {txt_path}")
    
    elapsed_time = time.time() - start_time
    print(f"Transcription completed in {elapsed_time:.2f} seconds")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transcribe audio files using Whisper")
    parser.add_argument("audio_path", help="Path to the audio file")
    parser.add_argument("--output", help="Path to save the transcript (default: same as input with .docx extension)")
    parser.add_argument("--model", default="large-v3", help="Whisper model size (default: large-v3)")
    parser.add_argument("--device", default="cuda", help="Device to use (cuda, cpu, mps)")
    parser.add_argument("--compute_type", default="float16", help="Compute type (float16, int8)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for processing")
    parser.add_argument("--language", help="Language to transcribe in (e.g., en, es). If not specified, language is auto-detected.")
    
    args = parser.parse_args()
    
    if not args.output:
        output_path = os.path.splitext(args.audio_path)[0] + ".docx"
    else:
        output_path = args.output
    
    transcribe_audio(
        args.audio_path, 
        output_path, 
        model_size=args.model,
        device=args.device,
        compute_type=args.compute_type,
        batch_size=args.batch_size,
        language=args.language
    )

