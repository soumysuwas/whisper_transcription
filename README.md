
conda create -n whisper_env python=3.9 -y
conda activate whisper_env
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
conda install -c pkgs/main cudnn=9.1.1.17=cuda12_1 -y
conda install -c conda-forge ffmpeg pandas numpy tqdm python-docx -y
pip install faster-whisper
conda install -c conda-forge sympy=1.13.1 -y
pip install faster-whisper
conda install -c conda-forge hf-xet -y

python batch_transcribe.py ~/projects/whisper_transcription/audio_files --output_dir ~/projects/whisper_transcription/transcript

----------------

conda env create --name whisper_env --file full-env.yml
