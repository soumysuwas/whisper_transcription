import os
import argparse
import glob
from transcribe import transcribe_audio

def batch_transcribe(input_path, output_dir, file_extensions=None, **kwargs):
    """
    Process audio files based on input path.
    If input_path is a directory, process all matching audio files.
    If input_path is a file, process just that file.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Default supported audio extensions if none provided
    if file_extensions is None:
        file_extensions = ('.mp3', '.wav', '.m4a', '.mp4', '.flac')
    
    # Check if input_path is a file or directory
    if os.path.isfile(input_path):
        # Process single file
        file_ext = os.path.splitext(input_path)[1].lower()
        if file_ext in file_extensions:
            print(f"Processing single file: {os.path.basename(input_path)}")
            output_path = os.path.join(output_dir, os.path.splitext(os.path.basename(input_path))[0] + ".docx")
            transcribe_audio(input_path, output_path, **kwargs)
        else:
            print(f"File {input_path} is not a supported audio format. Supported formats: {', '.join(file_extensions)}")
    else:
        # Process all matching files in directory
        files = []
        for ext in file_extensions:
            pattern = f"*{ext}"
            files.extend(glob.glob(os.path.join(input_path, pattern)))
        
        if not files:
            print(f"No audio files with extensions {file_extensions} found in {input_path}")
            return
        
        print(f"Found {len(files)} files to process")
        
        for i, audio_path in enumerate(files, 1):
            print(f"Processing file {i}/{len(files)}: {os.path.basename(audio_path)}")
            output_path = os.path.join(output_dir, os.path.splitext(os.path.basename(audio_path))[0] + ".docx")
            
            transcribe_audio(audio_path, output_path, **kwargs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch transcribe audio files")
    parser.add_argument("input_path", help="Path to audio file or directory containing audio files")
    parser.add_argument("--output_dir", help="Directory to save transcripts (default: same as input directory)")
    parser.add_argument("--extensions", nargs='+', default=['.mp3', '.wav', '.m4a', '.mp4', '.flac'], 
                        help="Audio file extensions to process (default: .mp3 .wav .m4a .mp4 .flac)")
    parser.add_argument("--model", default="large-v3", help="Whisper model size (default: large-v3)")
    parser.add_argument("--device", default="cuda", help="Device to use (cuda, cpu)")
    parser.add_argument("--compute_type", default="float16", help="Compute type (float16, int8)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for processing")
    parser.add_argument("--language", help="Language to transcribe in (e.g., en, es). If not specified, language is auto-detected.")
    
    args = parser.parse_args()
    
    # Determine output directory
    if args.output_dir:
        output_dir = args.output_dir
    elif os.path.isfile(args.input_path):
        # If input is a file, use its directory as default output
        output_dir = os.path.dirname(args.input_path)
        if not output_dir:  # If file is in current directory
            output_dir = "."
    else:
        # If input is a directory, use it as default output
        output_dir = args.input_path
    
    # Ensure extensions start with a dot
    extensions = [ext if ext.startswith('.') else f'.{ext}' for ext in args.extensions]
    
    batch_transcribe(
        args.input_path,
        output_dir,
        file_extensions=extensions,
        model_size=args.model,
        device=args.device,
        compute_type=args.compute_type,
        batch_size=args.batch_size,
        language=args.language
    )
