import time

import soundfile as sf
from voxcpm import VoxCPM

model = VoxCPM.from_pretrained(
    "/data/models/VoxCPM-0.5B",
    load_denoiser=True,
    optimize=False,
)

text = (
    '迈特芯专注于端侧大模型AI协处理器芯片研发，致力于为终端及具身智能市场提供新一代高词元效率的AI端侧芯片，'
    '赋能端侧个人智能体的本地化高效运行。'
)
#text = "香蕉的英文是banana， B A N A N A， 香蕉，banana"

PROMPT_PATH = '../zero_shot_prompt.wav'
PROMPT_TEXT = '希望你以后能够做得比我还好呦。'

start_time = time.time()

sample_rate = model.tts_model.sample_rate
with sf.SoundFile("output_voxcpm_0.5b_cloned.wav", mode="w", samplerate=sample_rate, channels=1) as f:
    # retry_badcase 在流式模式下不受支持（模型内部会警告并自动关闭），因此省略相关参数
    for i, chunk in enumerate(
        model.generate_streaming(
            text=text,
            prompt_wav_path=PROMPT_PATH,       # optional: path to a prompt speech for voice cloning
            prompt_text=PROMPT_TEXT,           # optional: reference text
            # LM guidance on LocDiT, higher for better adherence to the prompt, but maybe worse
            cfg_value=2.0,
            inference_timesteps=10,   # LocDiT inference timesteps, higher for better result, lower for fast speed
            normalize=True,           # enable external TN tool
            denoise=True,             # enable external Denoise tool
        )
    ):
        f.write(chunk)
        print(f"[chunk {i}] 写入 {chunk.shape[0]} 个采样点, 累计耗时 {time.time() - start_time:.2f}s", flush=True)

print(f"生成完成，总耗时 {time.time() - start_time:.2f}s")
