import time

import soundfile as sf
from tools.common import FIXTURE_SEED
from voxcpm import VoxCPM

# VoxCPM1.5 接口：VoxCPM(路径, optimize=False)，from_pretrained 直接转发；
# 无 load_denoiser，generate_streaming 无 normalize/denoise（原仓 1.5 不降噪、不规整）。
model = VoxCPM.from_pretrained(
    "/data/models/VoxCPM1.5",
    optimize=False,
)

# 固定录制文本，满足 QA §6.4 L4 至少 100 帧的要求。
text = (
    '迈特芯专注于端侧大模型AI协处理器芯片研发，致力于为终端及具身智能市场提供新一代高词元效率的AI端侧芯片，'
    '赋能端侧个人智能体的本地化高效运行。'
    '让智能触手可及，让计算无处不在，让每一台终端都拥有属于自己的智慧。'
)

PROMPT_PATH = '../assets/zero_shot_prompt.wav'
PROMPT_TEXT = '希望你以后能够做得比我还好呦。'

start_time = time.time()

sample_rate = model.tts_model.sample_rate
with sf.SoundFile("output_voxcpm1.5_cloned.wav", mode="w", samplerate=sample_rate, channels=1) as f:
    # retry_badcase 在流式模式下不受支持（模型内部会警告并自动关闭），因此省略相关参数
    for i, chunk in enumerate(
        model.generate_streaming(
            text=text,
            seed=FIXTURE_SEED,
            prompt_wav_path=PROMPT_PATH,       # optional: path to a prompt speech for voice cloning
            prompt_text=PROMPT_TEXT,           # optional: reference text
            # LM guidance on LocDiT, higher for better adherence to the prompt, but maybe worse
            cfg_value=2.0,
            inference_timesteps=10,   # LocDiT inference timesteps, higher for better result, lower for fast speed
        )
    ):
        f.write(chunk)
        print(f"[chunk {i}] 写入 {chunk.shape[0]} 个采样点, 累计耗时 {time.time() - start_time:.2f}s", flush=True)

print(f"生成完成，总耗时 {time.time() - start_time:.2f}s")
